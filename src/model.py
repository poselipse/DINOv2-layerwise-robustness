"""Frozen DINOv2 model: load it and read the patch features of its 12 layers."""

import torch

from src.config import NUM_LAYERS

# Average color and spread of ImageNet images: DINOv2 expects this normalization.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_model(device):
    """Download DINOv2 ViT-S/14 and freeze it."""
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model.requires_grad_(False)  # frozen: its weights never change
    return model.eval().to(device)


@torch.inference_mode()
def extract_features(model, images, norm):
    """Return patch features of all layers: (12 layers, B, 384, 32, 32).

    images: (B, 3, 448, 448) in [0, 1].
    norm: if True, apply the model's final LayerNorm to every layer.
    """
    device = next(model.parameters()).device
    images = images.to(device)
    images = (images - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    layers = model.get_intermediate_layers(
        images, n=range(NUM_LAYERS), reshape=True, norm=norm)
    return torch.stack(layers)
