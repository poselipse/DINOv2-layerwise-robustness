"""Confusion matrix, mIoU and bootstrap over images."""

import numpy as np
import torch

from src.config import IGNORE_LABEL, NUM_CLASSES, SEED


def confusion_matrix(predictions, targets):
    """Count pixels: entry [i, j] = pixels of true class i predicted as class j."""
    keep = targets != IGNORE_LABEL
    # Give each (true class, predicted class) pair its own number, then count.
    pairs = NUM_CLASSES * targets[keep] + predictions[keep]
    counts = torch.bincount(pairs, minlength=NUM_CLASSES ** 2)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()


def mean_iou(confusion):
    """mIoU from confusion matrices of shape (..., 21, 21).

    IoU of a class = correct pixels / (true pixels + predicted pixels - correct pixels).
    Classes that are absent from the true masks are left out of the mean.
    """
    confusion = np.asarray(confusion, dtype=np.float64)
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    true = confusion.sum(axis=-1)
    predicted = confusion.sum(axis=-2)
    union = true + predicted - correct
    present = true > 0
    iou = np.where(present, correct / np.maximum(union, 1), 0)
    return iou.sum(axis=-1) / present.sum(axis=-1)


def bootstrap_counts(n_images, n_samples=1000):
    """Draw n_images images with replacement, n_samples times.

    Entry [s, i] = how many times image i was drawn in sample s.
    """
    rng = np.random.default_rng(SEED)
    return rng.multinomial(n_images, np.full(n_images, 1 / n_images), size=n_samples)


def bootstrap_miou(confusions, counts):
    """mIoU of every bootstrap sample.

    confusions: one matrix per image, (n_images, 21, 21).
    counts: output of bootstrap_counts, (n_samples, n_images).
    Use the same counts for two layers to compare them on the same images.
    """
    flat = confusions.reshape(len(confusions), -1).astype(np.float64)
    totals = counts.astype(np.float64) @ flat  # sum over the images that were drawn
    return mean_iou(totals.reshape(-1, NUM_CLASSES, NUM_CLASSES))


def confidence_interval(samples):
    """95% interval: the middle 95% of the bootstrap values."""
    return np.percentile(samples, [2.5, 97.5])
