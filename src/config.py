"""Settings shared by all scripts: constants, run sizes and command-line options."""

import argparse
from pathlib import Path

import torch

SEED = 0

IMAGE_SIZE = 448          # images and masks are resized to 448 x 448
PATCH_SIZE = 14           # DINOv2 cuts the image into 14 x 14 pixel patches
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE  # 32 patches per side

NUM_CLASSES = 21          # 20 objects + background
IGNORE_LABEL = 255        # VOC "do not count this pixel" label
NUM_LAYERS = 12           # ViT-S/14 has 12 blocks

PATCHES_PER_IMAGE = 100   # patches sampled per image to train the heads
HELD_OUT_FRACTION = 0.2   # part of VOC train kept aside to make choices

# Number of (train, test) images for each run size. None = all images.
RUN_SIZES = {
    "smoke": (6, 4),      # local check: does the code run?
    "quick": (200, 100),  # Colab check: does the whole pipeline work?
    "full": (None, None), # the only run used for conclusions
}


def get_args():
    """Read the command-line options. They are the same for every script."""
    parser = argparse.ArgumentParser()
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true", help="10 images in total")
    size.add_argument("--quick", action="store_true", help="200 train / 100 test images")
    parser.add_argument("--no-norm", action="store_true",
                        help="do not apply DINOv2's final LayerNorm to the features")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"),
                        help="large temporary files (patch features)")
    parser.add_argument("--out-dir", type=Path, default=Path("results"),
                        help="heads, tables and figures (Google Drive on Colab)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0,
                        help="processes that load images in parallel")
    args = parser.parse_args()

    args.size = "smoke" if args.smoke else "quick" if args.quick else "full"
    args.norm = not args.no_norm
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    # One folder per setting, so that two runs never overwrite each other.
    run_name = f"{args.size}_{'norm' if args.norm else 'nonorm'}"
    args.cache_dir = args.cache_dir / run_name
    args.out_dir = args.out_dir / run_name
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{run_name}] device: {args.device}")
    return args
