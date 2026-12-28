"""Image corruptions. They are applied to images in [0, 1], before normalization."""

import math
import zlib

import torch
from torchvision.transforms.functional import gaussian_blur

from src.config import SEED

# condition name -> (type of corruption, sigma)
CONDITIONS = {
    "clean": (None, 0),
    "noise_0.08": ("noise", 0.08),
    "noise_0.12": ("noise", 0.12),
    "noise_0.18": ("noise", 0.18),
    "blur_1": ("blur", 1),  # blur sigma is in pixels of the 448 x 448 image
    "blur_2": ("blur", 2),
    "blur_4": ("blur", 4),
}


def add_noise(image, sigma, name):
    """Add an independent random value to every pixel and color channel."""
    # The seed depends on the image name: each image has its own noise pattern,
    # and that pattern is the same every time we run the code.
    generator = torch.Generator().manual_seed(SEED + zlib.crc32(name.encode()))
    noise = torch.randn(image.shape, generator=generator)
    return (image + sigma * noise).clamp(0, 1)


def blur(image, sigma):
    """Replace every pixel by a weighted average of its neighbours."""
    radius = math.ceil(3 * sigma)  # beyond 3 sigma the weights are almost zero
    return gaussian_blur(image, kernel_size=2 * radius + 1, sigma=float(sigma))


def corrupt(image, condition, name):
    """Apply one condition to one image of shape (3, H, W) in [0, 1]."""
    kind, sigma = CONDITIONS[condition]
    if kind == "noise":
        return add_noise(image, sigma, name)
    if kind == "blur":
        return blur(image, sigma)
    return image
