"""Step 4: poster figures (A1), saved as PDF and 300 dpi PNG at print size.

Run: python -m scripts.04_figures [--smoke | --quick]
"""

import matplotlib
matplotlib.use("Agg")  # draw to files, without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

from src.config import NUM_LAYERS, get_args
from src.corruptions import CONDITIONS
from src.data import VOCDataset, get_splits, prepare_voc
from src.model import extract_features, load_model

MM = 1 / 25.4  # matplotlib sizes are in inches

INK, GRAY, GRID = "#191919", "#666666", "#dddddd"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])
SEVERITY_COLORS = ["#84b9f3", "#257de0", "#0e3d7e"]  # mild, medium, strong

PCA_LAYERS = [3, 6, 9, 12]
PCA_CONDITIONS = {"clean": "Clean", "noise_0.18": "Noise σ = 0.18", "blur_4": "Blur σ = 4 px"}
PCA_IMAGE_INDEX = 0  # which test image to show

plt.rcParams.update({
    "font.size": 24, "axes.titlesize": 26, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GRAY, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,  # keep text editable in the PDF
    "figure.constrained_layout.use": True,
})


def save(fig, args, name):
    """Save one figure. Small runs are marked so nobody uses them as results."""
    if args.size != "full":
        fig.suptitle(f"CODE CHECK ONLY ({args.size} run)", color=GRAY)
    fig.savefig(args.out_dir / f"{name}.pdf")
    fig.savefig(args.out_dir / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"saved {name}")


def plot_heatmap(args):
    """Layer x condition table, colored by mIoU."""
    table = pd.read_csv(args.out_dir / "miou_test.csv", index_col="layer")
    best = pd.read_csv(args.out_dir / "best_layers.csv", index_col="condition")
    values = 100 * table.to_numpy()

    fig, ax = plt.subplots(figsize=(270 * MM, 300 * MM))
    image = ax.imshow(values, cmap=BLUES, aspect="auto")
    middle = (values.min() + values.max()) / 2
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            ax.text(col, row, f"{values[row, col]:.1f}", ha="center", va="center",
                    color="white" if values[row, col] > middle else INK)
    # Outline the layer chosen on the held-out images for each condition.
    for col, condition in enumerate(table.columns):
        row = best.loc[condition, "best_layer"] - 1
        ax.add_patch(plt.Rectangle((col - 0.46, row - 0.46), 0.92, 0.92,
                                   fill=False, edgecolor="#f47230", linewidth=5))
    # The middle column of each group also carries the group name.
    ax.set_xticks(range(7), ["Clean", "0.08", "0.12\nNoise σ", "0.18",
                             "1", "2\nBlur σ (px)", "4"])
    ax.set_yticks(range(NUM_LAYERS), range(1, NUM_LAYERS + 1))
    ax.set_xlabel("Orange box: best layer on held-out images")
    ax.set_ylabel("DINOv2 layer")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    # White lines separate the cells and the three groups of conditions.
    for x in range(1, 7):
        ax.axvline(x - 0.5, color="white", linewidth=10 if x in (1, 4) else 2)
    for y in range(1, NUM_LAYERS):
        ax.axhline(y - 0.5, color="white", linewidth=2)
    fig.colorbar(image, ax=ax, location="top", label="Test mIoU (%)", aspect=40)
    save(fig, args, "heatmap")


def plot_curves(args, csv_name, column, ylabel, name, show_clean):
    """One value per layer: noise (left) and blur (right), with 95% intervals."""
    table = pd.read_csv(args.out_dir / csv_name)

    def draw(ax, condition, color, label):
        rows = table[table["condition"] == condition]
        ax.fill_between(rows["layer"], 100 * rows["ci_low"], 100 * rows["ci_high"],
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(rows["layer"], 100 * rows[column], color=color, label=label,
                linewidth=4, marker="o", markersize=11, markeredgecolor="white")

    fig, axes = plt.subplots(1, 2, figsize=(270 * MM, 210 * MM), sharey=True)
    for ax, kind, title, unit in [(axes[0], "noise", "Gaussian noise", ""),
                                  (axes[1], "blur", "Gaussian blur", " px")]:
        if show_clean:
            draw(ax, "clean", INK, "Clean")
        else:  # the clean score is 100% by definition: a reference line is enough
            ax.axhline(100, color=GRAY, linewidth=3, linestyle="--", label="Clean = 100%")
        severities = [(c, sigma) for c, (k, sigma) in CONDITIONS.items() if k == kind]
        for (condition, sigma), color in zip(severities, SEVERITY_COLORS):
            draw(ax, condition, color, f"σ = {sigma}{unit}")
        ax.set_title(title)
        ax.set_xlabel("DINOv2 layer")
        ax.set_xticks([3, 6, 9, 12])
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    axes[0].set_ylabel(ylabel)
    save(fig, args, name)


def pca_colors(clean, others):
    """Turn features into RGB colors with the 3 main directions of the clean image.

    clean: (1024 patches, 384). others: list of arrays of the same shape.
    The same directions and color scale are used everywhere, so the same color
    means the same kind of feature in the clean and corrupted images.
    """
    mean = clean.mean(dim=0)
    _, _, directions = torch.linalg.svd(clean - mean, full_matrices=False)
    projected = [(x - mean) @ directions[:3].T for x in [clean] + others]
    low = projected[0].quantile(0.02, dim=0)
    high = projected[0].quantile(0.98, dim=0)
    return [((p - low) / (high - low)).clamp(0, 1).reshape(32, 32, 3) for p in projected]


def plot_pca(args):
    """Patch features of one test image at layers 3, 6, 9, 12."""
    voc_dir = prepare_voc(args.data_dir)
    names = get_splits(voc_dir, args.size)["test"]
    images = torch.stack([VOCDataset(voc_dir, names, condition)[PCA_IMAGE_INDEX][0]
                          for condition in PCA_CONDITIONS])
    features = extract_features(load_model(args.device), images, args.norm)
    features = features.flatten(3).transpose(2, 3).cpu()  # (12, 3 images, 1024, 384)

    fig, axes = plt.subplots(3, 5, figsize=(550 * MM, 350 * MM))
    for row, label in enumerate(PCA_CONDITIONS.values()):
        axes[row, 0].imshow(images[row].permute(1, 2, 0).numpy())
        axes[row, 0].set_ylabel(label)
    axes[0, 0].set_title("Input image")
    for col, layer in enumerate(PCA_LAYERS, start=1):
        clean, *corrupted = features[layer - 1]
        for row, colors in enumerate(pca_colors(clean, corrupted)):
            axes[row, col].imshow(colors.numpy())
        axes[0, col].set_title(f"Layer {layer}")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    save(fig, args, "pca")
    print(f"PCA image: {names[PCA_IMAGE_INDEX]}")


def main():
    args = get_args()
    plot_heatmap(args)
    plot_curves(args, "miou_test_with_ci.csv", "miou",
                "Test mIoU (%), 95% CI", "curves", show_clean=True)
    plot_curves(args, "retained_test_with_ci.csv", "retained",
                "Clean mIoU kept (%), 95% CI", "retained", show_clean=False)
    plot_pca(args)


if __name__ == "__main__":
    main()
