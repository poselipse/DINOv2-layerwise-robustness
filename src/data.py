"""Pascal VOC 2012: download, splits, image loading and patch labels."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.utils import download_and_extract_archive

from src.config import (HELD_OUT_FRACTION, IGNORE_LABEL, IMAGE_SIZE, NUM_CLASSES,
                        PATCH_SIZE, RUN_SIZES, SEED)
from src.corruptions import corrupt

VOC_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
VOC_MD5 = "6cd6e144f989b92b3379bac3b3de84fd"


def prepare_voc(data_dir):
    """Download VOC 2012 if needed and return its folder."""
    voc_dir = data_dir / "VOCdevkit" / "VOC2012"
    # SegmentationClass is the last folder in the archive that we need.
    if not (voc_dir / "SegmentationClass").exists():
        download_and_extract_archive(VOC_URL, str(data_dir), md5=VOC_MD5)
    return voc_dir


def read_names(voc_dir, split):
    """Read the official list of image names ("train" or "val")."""
    path = voc_dir / "ImageSets" / "Segmentation" / f"{split}.txt"
    return path.read_text().split()


def get_splits(voc_dir, size):
    """Return three lists of image names: train, held_out and test.

    train and held_out both come from VOC train. test comes from VOC val.
    """
    n_train, n_test = RUN_SIZES[size]
    rng = np.random.default_rng(SEED)
    # Shuffle, then keep the first n images (None keeps all of them).
    train_names = rng.permutation(read_names(voc_dir, "train")).tolist()[:n_train]
    test_names = rng.permutation(read_names(voc_dir, "val")).tolist()[:n_test]

    n_held_out = round(HELD_OUT_FRACTION * len(train_names))
    return {
        "train": train_names[n_held_out:],
        "held_out": train_names[:n_held_out],
        "test": test_names,
    }


class VOCDataset(Dataset):
    """Gives (image, mask) pairs. The image is corrupted, the mask never is."""

    def __init__(self, voc_dir, names, condition="clean"):
        self.voc_dir = voc_dir
        self.names = names
        self.condition = condition

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = Image.open(self.voc_dir / "JPEGImages" / f"{name}.jpg").convert("RGB")
        mask = Image.open(self.voc_dir / "SegmentationClass" / f"{name}.png")

        size = (IMAGE_SIZE, IMAGE_SIZE)
        image = image.resize(size, Image.Resampling.BILINEAR)
        # "Nearest" copies existing labels: averaging class numbers has no meaning.
        mask = mask.resize(size, Image.Resampling.NEAREST)

        # (H, W, 3) values in 0..255 -> (3, H, W) values in [0, 1]
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        mask = torch.from_numpy(np.array(mask)).long()
        return corrupt(image, self.condition, name), mask


def patch_labels(masks):
    """Majority class of each patch: (B, 448, 448) -> (B, 32, 32).

    A patch gets IGNORE_LABEL if "ignored" is its most frequent label.
    """
    # Give the ignored pixels their own class number (21) so we can count them.
    masks = torch.where(masks == IGNORE_LABEL, NUM_CLASSES, masks)
    one_hot = F.one_hot(masks, NUM_CLASSES + 1).permute(0, 3, 1, 2).float()
    # The average of a 0/1 map over a patch is the share of each class in it.
    shares = F.avg_pool2d(one_hot, kernel_size=PATCH_SIZE)
    labels = shares.argmax(dim=1)
    return torch.where(labels == NUM_CLASSES, IGNORE_LABEL, labels)
