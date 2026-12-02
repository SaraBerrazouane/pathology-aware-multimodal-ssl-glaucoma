# Pathology-Aware Multimodal Self-Supervised Learning for Glaucoma Progression Prediction

Implementation of a pathology-aware multimodal self-supervised learning (SSL) method for predicting glaucoma progression. It was developed for my final-year research project (State Engineer / Master's in Intelligent Systems and Data Science, ESI Algeria), in collaboration with LaTIM (INSERM UMR 1101, France).

## Overview

The model learns from three complementary modalities, stacked into a 12-channel input (225×225):

| Channel(s) | Modality |
|---|---|
| 0 | RNFL thickness map (RNFLT) |
| 1–10 | 10 OCT B-scans (evenly sampled) |
| 11 | Visual field (VF) total-deviation map, upsampled from the 24-2 grid |

Pretraining uses a 3-way contrastive objective with **pathology-aware augmentations that depend on the disease status of each eye**:

- **Healthy eyes:** a local, inward-bulge deformation of the B-scans, restricted to a retinal region of interest (CLAHE, Otsu thresholding, largest connected component).
- **Glaucomatous eyes (VF-Guided Progressive Scotoma Degradation, VFPSD):** the visual-field map is degraded to simulate plausible progression:
  1. **D1:** detect existing scotomas from depressed TD values.
  2. **D2:** find the scotoma boundary and weight it with an arcuate nerve-fibre-bundle prior.
  3. **D3:** stochastically expand the scotoma, scaled by baseline VF severity (two independent views).
  4. **D4:** apply Gaussian smoothing for realistic scotoma morphology.
  5. **D5:** depress the VF values in the expanded region (values are never increased).

  The two independently degraded views form the positive pair and the original is the negative anchor. Structural channels are left unchanged.

The backbone is DenseNet-121 (timm). Evaluation covers a linear probe and full fine-tuning on progression prediction, reporting accuracy, sensitivity, specificity, F1, AUC-ROC and AUPRC.

## Repository content

- `glaucoma_ssl.py`: the full pipeline (data loading, augmentations, SSL pretraining, linear probe, fine-tuning, evaluation, VFPSD visualisations).
- `requirements.txt`: Python dependencies.

## Data

The dataset is **not included** (patient data). The code expects this layout:

```
dataset-001/
├── RNFLT/   *.npz   (keys: rnflt, tds, glaucoma, progression)
└── Bscan/   *.npz   (key: bscans)
```

Files in `RNFLT/` and `Bscan/` must share the same filenames.

## Installation

```bash
git clone https://github.com/SaraBerrazouane/pathology-aware-multimodal-ssl-glaucoma.git
cd pathology-aware-multimodal-ssl-glaucoma
pip install -r requirements.txt
```

## Usage

```bash
# Linux / macOS
export DATASET_ROOT=/path/to/dataset-001
python glaucoma_ssl.py

# Windows (PowerShell)
$env:DATASET_ROOT="C:\path\to\dataset-001"
python glaucoma_ssl.py
```

Plots, metric tables, t-SNE and VFPSD visualisations are saved to `./results`. Resumable checkpoints are saved to `./checkpoints`.

A GPU is strongly recommended (default: 200 pretraining epochs, 10 fine-tuning epochs).

## Author

Sara Berrazouane

## License

MIT
