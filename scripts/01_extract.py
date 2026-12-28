"""Step 1: save the features of random patches from clean images.

Run: python -m scripts.01_extract [--smoke | --quick]
"""

import torch
from torch.utils.data import DataLoader

from src.config import IGNORE_LABEL, PATCHES_PER_IMAGE, SEED, get_args
from src.data import VOCDataset, get_splits, patch_labels, prepare_voc
from src.model import extract_features, load_model


def sample_patches(model, loader, norm, generator):
    """Return features (12 layers, N patches, 384) and labels (N patches)."""
    all_features, all_labels = [], []
    for images, masks in loader:
        features = extract_features(model, images, norm)  # (12, B, 384, 32, 32)
        features = features.flatten(3).cpu()              # (12, B, 384, 1024)
        labels = patch_labels(masks).flatten(1)           # (B, 1024)

        for i in range(len(images)):
            # Shuffle the patches that have a label and keep the first 100.
            valid = torch.nonzero(labels[i] != IGNORE_LABEL).squeeze(1)
            order = torch.randperm(len(valid), generator=generator)
            chosen = valid[order[:PATCHES_PER_IMAGE]]
            # The same patches are used for the 12 layers.
            all_features.append(features[:, i, :, chosen].transpose(1, 2).half())
            all_labels.append(labels[i, chosen])
    return torch.cat(all_features, dim=1), torch.cat(all_labels)


def main():
    args = get_args()
    voc_dir = prepare_voc(args.data_dir)
    splits = get_splits(voc_dir, args.size)
    model = load_model(args.device)
    generator = torch.Generator().manual_seed(SEED)

    for split in ["train", "held_out"]:
        dataset = VOCDataset(voc_dir, splits[split], condition="clean")
        loader = DataLoader(dataset, args.batch_size, num_workers=args.workers)
        features, labels = sample_patches(model, loader, args.norm, generator)
        torch.save({"features": features, "labels": labels},
                   args.cache_dir / f"{split}.pt")
        print(f"{split}: {len(dataset)} images, features {tuple(features.shape)}, "
              f"{len(labels.unique())} classes")


if __name__ == "__main__":
    main()
