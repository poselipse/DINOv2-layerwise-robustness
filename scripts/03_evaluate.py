"""Step 3: pixel-level mIoU of every layer under every condition.

Run: python -m scripts.03_evaluate [--smoke | --quick]
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import IMAGE_SIZE, NUM_LAYERS, get_args
from src.corruptions import CONDITIONS
from src.data import VOCDataset, get_splits, prepare_voc
from src.metrics import (bootstrap_counts, bootstrap_miou, confidence_interval,
                         confusion_matrix, mean_iou)
from src.model import extract_features, load_model


@torch.inference_mode()
def predict(features, head):
    """Class of every pixel, for one layer: (B, 384, 32, 32) -> (B, 448, 448)."""
    x = (features - head["mean"].view(-1, 1, 1)) / head["std"].view(-1, 1, 1)
    # Apply the linear head to every patch.
    logits = torch.einsum("bdhw,cd->bchw", x, head["weight"])
    logits = logits + head["bias"].view(-1, 1, 1)
    # 32 x 32 scores -> 448 x 448 scores, then keep the best class.
    logits = F.interpolate(logits, size=IMAGE_SIZE, mode="bilinear", align_corners=False)
    return logits.argmax(dim=1)


def evaluate(model, heads, loader, norm, device):
    """One confusion matrix per image and per layer: (N images, 12, 21, 21)."""
    confusions = []
    for images, masks in loader:
        features = extract_features(model, images, norm)
        masks = masks.to(device)
        batch = [[] for _ in images]
        for layer in range(NUM_LAYERS):
            head = {key: value[layer] for key, value in heads.items()}
            predictions = predict(features[layer], head)
            for i in range(len(images)):
                batch[i].append(confusion_matrix(predictions[i], masks[i]))
        confusions.extend(batch)
    return np.array(confusions, dtype=np.int32)


def make_miou_table(confusions):
    """One row per layer and condition: mIoU with its 95% interval."""
    rows = []
    for condition, matrices in confusions.items():
        counts = bootstrap_counts(len(matrices))
        for layer in range(NUM_LAYERS):
            low, high = confidence_interval(bootstrap_miou(matrices[:, layer], counts))
            rows.append({"layer": layer + 1, "condition": condition,
                         "miou": mean_iou(matrices[:, layer].sum(axis=0)),
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def make_retained_table(confusions):
    """Share of its own clean mIoU that each layer keeps under each condition."""
    counts = bootstrap_counts(len(confusions["clean"]))
    rows = []
    for layer in range(NUM_LAYERS):
        clean = confusions["clean"][:, layer]
        clean_samples = bootstrap_miou(clean, counts)
        for condition, matrices in confusions.items():
            corrupted = matrices[:, layer]
            # Paired: the clean and corrupted scores use the same drawn images.
            low, high = confidence_interval(bootstrap_miou(corrupted, counts) / clean_samples)
            rows.append({"layer": layer + 1, "condition": condition,
                         "retained": mean_iou(corrupted.sum(axis=0)) / mean_iou(clean.sum(axis=0)),
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def paired_gap(matrices, layer_a, layer_b):
    """mIoU of layer_a minus mIoU of layer_b, with its 95% interval."""
    counts = bootstrap_counts(len(matrices))
    # Paired: both layers are scored on the same drawn images.
    samples = (bootstrap_miou(matrices[:, layer_a], counts)
               - bootstrap_miou(matrices[:, layer_b], counts))
    low, high = confidence_interval(samples)
    miou = mean_iou(matrices.sum(axis=0))
    return {"gap": miou[layer_a] - miou[layer_b], "gap_ci_low": low, "gap_ci_high": high}


def compare_best_layers(held_out, test):
    """Does the best layer change under corruption?

    Layers are chosen on the held-out images. The gap is measured on the test images.
    """
    best = {condition: int(mean_iou(matrices.sum(axis=0)).argmax())
            for condition, matrices in held_out.items()}
    clean_best = best["clean"]
    rows = []
    for condition, matrices in test.items():
        layer = best[condition]
        miou = mean_iou(matrices.sum(axis=0))
        rows.append({"condition": condition,
                     "best_layer": layer + 1, "clean_best_layer": clean_best + 1,
                     "miou_best_layer": miou[layer],
                     "miou_clean_best_layer": miou[clean_best],
                     **paired_gap(matrices, layer, clean_best)})
    return pd.DataFrame(rows)


def compare_runner_up(held_out, test):
    """How far ahead is the best layer? Compare it with the second best layer.

    Both layers are chosen on the held-out images. The gap is measured on the test
    images, so it can be negative.
    """
    rows = []
    for condition, matrices in test.items():
        held_out_miou = mean_iou(held_out[condition].sum(axis=0))
        first, second = np.argsort(-held_out_miou, kind="stable")[:2]
        miou = mean_iou(matrices.sum(axis=0))
        rows.append({"condition": condition,
                     "best_layer": first + 1, "second_layer": second + 1,
                     "miou_best_layer": miou[first], "miou_second_layer": miou[second],
                     **paired_gap(matrices, first, second)})
    return pd.DataFrame(rows)


def main():
    args = get_args()
    voc_dir = prepare_voc(args.data_dir)
    splits = get_splits(voc_dir, args.size)
    model = load_model(args.device)
    heads = torch.load(args.out_dir / "heads.pt", map_location=args.device)

    results = {}
    for split in ["held_out", "test"]:
        results[split] = {}
        for condition in CONDITIONS:
            dataset = VOCDataset(voc_dir, splits[split], condition)
            loader = DataLoader(dataset, args.batch_size, num_workers=args.workers)
            results[split][condition] = evaluate(model, heads, loader, args.norm, args.device)
            print(f"{split} / {condition}: {len(dataset)} images done", flush=True)
        # Raw counts: the tables can be computed again without the model.
        np.savez_compressed(args.out_dir / f"confusions_{split}.npz", **results[split])

        table = make_miou_table(results[split])
        table.to_csv(args.out_dir / f"miou_{split}_with_ci.csv", index=False)
        # Expected output 1: one row per layer, one column per condition.
        wide = table.pivot(index="layer", columns="condition", values="miou")
        wide[list(CONDITIONS)].to_csv(args.out_dir / f"miou_{split}.csv")

    retained = make_retained_table(results["test"])
    retained.to_csv(args.out_dir / "retained_test_with_ci.csv", index=False)
    wide = retained.pivot(index="layer", columns="condition", values="retained")
    wide[list(CONDITIONS)].to_csv(args.out_dir / "retained_test.csv")

    best = compare_best_layers(results["held_out"], results["test"])
    best.to_csv(args.out_dir / "best_layers.csv", index=False)
    print(best.round(3).to_string(index=False))

    runner_up = compare_runner_up(results["held_out"], results["test"])
    runner_up.to_csv(args.out_dir / "runner_up.csv", index=False)
    print(runner_up.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
