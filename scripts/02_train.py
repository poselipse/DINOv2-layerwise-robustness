"""Step 2: train one linear head per layer, on clean patches only.

Run: python -m scripts.02_train [--smoke | --quick]
"""

import pandas as pd
import torch
import torch.nn.functional as F

from src.config import NUM_CLASSES, NUM_LAYERS, SEED, get_args
from src.metrics import confusion_matrix, mean_iou

# Every layer tries the same settings.
LEARNING_RATES = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
WEIGHT_DECAYS = [0.0, 0.1]
EPOCHS = 20
BATCH_SIZE = 1024


def train_head(features, labels, lr, weight_decay):
    """Train one linear layer: 384 features -> 21 class scores."""
    torch.manual_seed(SEED)  # same start and same order of patches for every head
    head = torch.nn.Linear(features.shape[1], NUM_CLASSES).to(features.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(EPOCHS):
        order = torch.randperm(len(features)).to(features.device)
        for batch in order.split(BATCH_SIZE):
            loss = F.cross_entropy(head(features[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head


def main():
    args = get_args()
    train = torch.load(args.cache_dir / "train.pt")
    held_out = torch.load(args.cache_dir / "held_out.pt")
    train_labels = train["labels"].to(args.device)
    held_out_labels = held_out["labels"].to(args.device)

    heads, search, edge_layers = [], [], []
    for layer in range(NUM_LAYERS):
        x_train = train["features"][layer].float().to(args.device)
        x_held_out = held_out["features"][layer].float().to(args.device)

        # Standardize: mean 0 and spread 1, computed on the train patches only.
        mean, std = x_train.mean(dim=0), x_train.std(dim=0) + 1e-6
        x_train = (x_train - mean) / std
        x_held_out = (x_held_out - mean) / std

        best_score = -1
        for lr in LEARNING_RATES:
            for weight_decay in WEIGHT_DECAYS:
                head = train_head(x_train, train_labels, lr, weight_decay)
                predictions = head(x_held_out).argmax(dim=1)
                score = mean_iou(confusion_matrix(predictions, held_out_labels))
                search.append({"layer": layer + 1, "lr": lr, "weight_decay": weight_decay,
                               "held_out_patch_miou": score})
                if score > best_score:
                    best_score, best_lr = score, lr
                    best = {"mean": mean, "std": std,
                            "weight": head.weight.detach(), "bias": head.bias.detach()}
        heads.append(best)
        if best_lr in (min(LEARNING_RATES), max(LEARNING_RATES)):
            edge_layers.append(layer + 1)
        print(f"layer {layer + 1:2d}: best held-out patch mIoU {best_score:.3f} (lr {best_lr})")

    # Stack the 12 heads: for example "weight" has shape (12, 21, 384).
    stacked = {key: torch.stack([head[key] for head in heads]).cpu() for key in heads[0]}
    torch.save(stacked, args.out_dir / "heads.pt")
    pd.DataFrame(search).to_csv(args.out_dir / "hyperparameter_search.csv", index=False)

    # At the edge of the grid, an even smaller or larger value could be better.
    if edge_layers:
        print(f"WARNING: the best learning rate is at the edge of {LEARNING_RATES} "
              f"for layers {edge_layers}. Widen the grid for ALL layers and train again.")


if __name__ == "__main__":
    main()
