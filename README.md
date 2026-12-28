# DINOv2 layer-wise robustness

**Does the best DINOv2 layer for local (patch) features change when images are corrupted?**

Course project based on [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).

**Authors:** Papa Omar Sokhna and Alioune Badara Ndao

**Poster:** [A1 poster (PDF)](poster/DINOv2_poster_A1.pdf)

> Status: both full runs are done, with and without DINOv2's final LayerNorm.

## Results

**On this benchmark, the best layer does not change: layer 12, the last one, is the best layer in all 7 conditions.** Layer 11 is second every time.

The table and the figures below come from the full run with the final LayerNorm (`norm=True`), on the 1,449 images of VOC val. Scores are mIoU in %, gaps are in mIoU points, and brackets are 95% bootstrap intervals.

| Condition | Layer 12 | Layer 11 | Gap (layer 12 - layer 11) | Clean mIoU kept by layer 12 |
|---|---|---|---|---|
| Clean | 78.6 [77.3, 79.7] | 66.0 | 12.6 [11.7, 13.6] | 100.0% |
| Noise, sigma 0.08 | 77.4 [76.1, 78.7] | 63.7 | 13.7 [12.6, 14.6] | 98.5% |
| Noise, sigma 0.12 | 75.7 [74.4, 77.1] | 61.1 | 14.7 [13.6, 15.8] | 96.3% |
| Noise, sigma 0.18 | 70.2 [68.5, 71.7] | 54.1 | 16.2 [14.9, 17.5] | 89.3% |
| Blur, sigma 1 px | 78.4 [77.2, 79.6] | 65.8 | 12.6 [11.7, 13.6] | 99.8% |
| Blur, sigma 2 px | 78.1 [76.8, 79.2] | 65.5 | 12.6 [11.6, 13.5] | 99.4% |
| Blur, sigma 4 px | 73.9 [72.4, 75.2] | 60.2 | 13.7 [12.5, 14.7] | 94.0% |

- **The lead of layer 12 is clear.** The interval of the gap is above 0 in every condition. The gap grows from 12.6 points on clean images to 16.2 under the strongest noise.
- **Early and middle layers suffer most.** Under the strongest noise, layer 5 keeps only 18.5% of its clean mIoU, while layer 12 keeps 89.3%. Under the strongest blur, layer 3 keeps 29.5% and layer 12 keeps 94.0%.
- **Light blur has almost no effect on late layers.** At sigma 1 px, layers 10, 11 and 12 each keep more than 99.7% of their clean mIoU.

### Does the final LayerNorm explain the win of layer 12?

**No.** DINOv2's final LayerNorm was trained for layer 12, so applying it to every layer could favor layer 12. We therefore repeated the full run without it (`--no-norm`), training the 12 heads again. Layer 12 is still the best layer and layer 11 the second in all 7 conditions.

| Condition | Layer 12, with LayerNorm | Layer 12, without | Gap with layer 11, with LayerNorm | Gap with layer 11, without |
|---|---|---|---|---|
| Clean | 78.6 | 78.4 | 12.6 [11.7, 13.6] | 12.6 [11.6, 13.6] |
| Noise, sigma 0.08 | 77.4 | 76.9 | 13.7 [12.6, 14.6] | 13.3 [12.3, 14.3] |
| Noise, sigma 0.12 | 75.7 | 74.9 | 14.7 [13.6, 15.8] | 14.0 [13.0, 15.2] |
| Noise, sigma 0.18 | 70.2 | 68.8 | 16.2 [14.9, 17.5] | 15.0 [13.8, 16.2] |
| Blur, sigma 1 px | 78.4 | 78.2 | 12.6 [11.7, 13.6] | 12.6 [11.6, 13.6] |
| Blur, sigma 2 px | 78.1 | 77.8 | 12.6 [11.6, 13.5] | 12.5 [11.5, 13.5] |
| Blur, sigma 4 px | 73.9 | 73.0 | 13.7 [12.5, 14.7] | 13.0 [11.8, 14.0] |

- **The gap stays clear without LayerNorm:** 12.5 to 15.0 points, and every interval is above 0.
- **Layer 12 scores slightly higher with LayerNorm in every condition.** The difference goes from 0.2 points to 1.4 points under the strongest noise. We did not compute an interval for this difference.

### mIoU of each layer under each condition

<img src="results/full_norm/heatmap.png" width="600" alt="Heatmap of test mIoU for 12 layers and 7 conditions. Layer 12 has the highest score in every column.">

### Clean and corrupted images, layer by layer

<img src="results/full_norm/curves.png" width="700" alt="Test mIoU per layer for clean, noisy and blurred images. Every curve peaks at layer 12.">

### Share of the clean mIoU kept by each layer

A layer can keep a large share of a very low score, so read this figure together with the heatmap.

<img src="results/full_norm/retained.png" width="700" alt="Share of its clean mIoU that each layer keeps under noise and blur. Late layers keep the most.">

### Patch features (PCA)

One test image. For each layer, the three main directions of the clean features are shown as red, green and blue, and the same directions are used for the corrupted images. Compare colors from top to bottom, not between layers.

<img src="results/full_norm/pca.png" width="900" alt="PCA colors of patch features at layers 3, 6, 9 and 12 for a clean, a noisy and a blurred image of a car.">

All tables and figures are in `results/full_norm/` and `results/full_nonorm/`. `results/run_info.txt` lists the code and package versions of the Colab sessions; the last entry is the version of the code used for the full runs.

## Method

1. A frozen DINOv2 ViT-S/14 turns each 448 x 448 image into 32 x 32 patch features, at each of its 12 layers.
2. For each layer, a linear head learns to predict the class of a patch, on **clean** Pascal VOC 2012 images only.
3. The 12 heads are tested on clean images, Gaussian noise (sigma 0.08, 0.12, 0.18 on the [0, 1] scale) and Gaussian blur (sigma 1, 2, 4 px).
4. The score is the pixel-level mIoU, with 95% bootstrap intervals over images.

| Images | From | Used for |
|---|---|---|
| train (1,171) | 80% of VOC train | training the heads |
| held-out (293) | 20% of VOC train | choosing hyperparameters (clean images) and the best layer for each condition |
| test (1,449) | VOC val | final scores only |

To answer the question, we compare the best layer under each corruption with the best layer on clean images, using a paired bootstrap on the test images. If the interval of the gap contains 0, we cannot say that one layer is better than the other.

## Run it

### On Colab (GPU): quick and full runs

Open `notebooks/colab.ipynb` in Colab and follow the steps. Results are saved to Google Drive.

### On an Intel Mac (CPU): code check on 10 images

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-local.txt
export SSL_CERT_FILE=$(python -m certifi)   # needed with Python from python.org

python -m scripts.01_extract --smoke
python -m scripts.02_train --smoke
python -m scripts.03_evaluate --smoke
python -m scripts.04_figures --smoke
```

The first command downloads VOC 2012 (2 GB).

### Options

| Option | Effect |
|---|---|
| `--smoke` | 6 train and 4 test images, code check only |
| `--quick` | 200 train and 100 test images, pipeline check only |
| (none) | all images |
| `--no-norm` | do not apply DINOv2's final LayerNorm to the features |

Use the same options for the four scripts.

## Outputs

Each run writes to its own folder, for example `results/full_norm/` (with LayerNorm) and `results/full_nonorm/` (without).

| File | Content |
|---|---|
| `miou_test.csv` | mIoU for each layer (rows) and condition (columns) |
| `miou_test_with_ci.csv` | the same scores with 95% intervals |
| `best_layers.csv` | best layer for each condition, and its gap with the best clean layer |
| `runner_up.csv` | gap between the best and second best layers for each condition (both chosen on held-out images) |
| `hyperparameter_search.csv` | held-out patch mIoU of every setting tried for each head |
| `retained_test.csv` | share of its own clean mIoU that each layer keeps under each condition |
| `retained_test_with_ci.csv` | the same shares with 95% intervals |
| `heatmap`, `curves`, `retained`, `pca` | poster figures (PDF and 300 dpi PNG) |

## Code

| File | Role |
|---|---|
| `src/config.py` | settings and command-line options |
| `src/data.py` | VOC images, splits and patch labels |
| `src/corruptions.py` | Gaussian noise and blur |
| `src/model.py` | frozen DINOv2 and its 12 layers of features |
| `src/metrics.py` | confusion matrix, mIoU and bootstrap |
| `scripts/01_extract.py` to `04_figures.py` | the four steps, in order |

## Limitations

- **Pretraining overlap.** VOC 2012 segmentation images were used to retrieve part of DINOv2's pretraining data (tables 15 and 18 of the paper). Absolute scores may be optimistic.
- **Limited corruptions.** Only noise and blur are tested, and blur is also one of DINOv2's training augmentations.
- **One model, one dataset.** Results may not transfer to larger models or other data.
- **Linear heads trained on clean images.** We measure what stays linearly readable under corruption, not all the information in a layer.
- **Single seed.** The intervals reflect the choice of test images, not the variability of head training.
