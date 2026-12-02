"""
Pathology-aware multimodal self-supervised learning for glaucoma progression
prediction.

Input: 12 channels (225x225) = 1 RNFL thickness map + 10 OCT B-scans + 1 visual
field (VF) total-deviation map.

Pretraining: 3-way contrastive loss with disease-dependent augmentations.
  - healthy eyes   -> local inward bulge on the B-scans
  - glaucomatous   -> VF-guided progressive scotoma degradation (VFPSD)

Evaluation: linear probe and full fine-tuning on progression prediction.

Usage:
    export DATASET_ROOT=/path/to/dataset-001
    python glaucoma_ssl.py
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndimage
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.patches import FancyArrowPatch
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from torch.utils.data import DataLoader, Dataset, random_split

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATASET_ROOT = os.environ.get("DATASET_ROOT", "./dataset-001")
RNFLT_DIR = os.path.join(DATASET_ROOT, "RNFLT")
BSCAN_DIR = os.path.join(DATASET_ROOT, "Bscan")

RESULTS_DIR = "./results"
CKPT_DIR = "./checkpoints"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRETRAIN_EPOCHS = 200
FINETUNE_EPOCHS = 10
SEED = 42
N_BSCANS = 10


# -----------------------------------------------------------------------------
# Checkpoint helpers
# -----------------------------------------------------------------------------
def ckpt_path(name):
    return os.path.join(CKPT_DIR, f"{name}.pt")


def save_ckpt(name, model, optimizer, epoch, extra=None):
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    torch.save(state, ckpt_path(name))


def load_ckpt(name, model, optimizer):
    """Resume from a checkpoint. Returns (last_epoch, extra_dict)."""
    path = ckpt_path(name)
    if not os.path.exists(path):
        return 0, {}
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    extra = {k: v for k, v in ckpt.items()
             if k not in ("epoch", "model_state", "optimizer_state")}
    print(f"  [resume] {name}: continuing from epoch {ckpt['epoch'] + 1}")
    return ckpt["epoch"], extra


def results_path():
    return os.path.join(CKPT_DIR, "results_so_far.pt")


def save_results_so_far(results):
    torch.save(results, results_path())


def load_results_so_far():
    path = results_path()
    if os.path.exists(path):
        results = torch.load(path, weights_only=False)
        print(f"  [resume] loaded {len(results)} completed entries")
        return results
    return {}


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
def vf_to_matrix(vec):
    """Map the 52 24-2 visual-field values onto an 8x9 grid (NaN = no point)."""
    mat = np.full((8, 9), np.nan, dtype=np.float32)
    mat[0, 3:7] = vec[0:4]
    mat[1, 2:8] = vec[4:10]
    mat[2, 1:] = vec[10:18]
    mat[3, :7] = vec[18:25]
    mat[3, 8] = vec[25]
    mat[4, :7] = vec[26:33]
    mat[4, 8] = vec[33]
    mat[5, 1:] = vec[34:42]
    mat[6, 2:8] = vec[42:48]
    mat[7, 3:7] = vec[48:52]
    return mat


def upsample_vf_to_size(vf_mat, target_shape=(225, 225)):
    """Bilinear upsampling of the VF grid; locations without a test point stay 0."""
    missing = np.isnan(vf_mat)
    vf_mat = np.nan_to_num(vf_mat, nan=0.0)
    vf = cv2.resize(vf_mat, target_shape, interpolation=cv2.INTER_LINEAR)
    valid = cv2.resize((~missing).astype(np.float32), target_shape,
                       interpolation=cv2.INTER_NEAREST)
    vf[valid < 0.5] = 0.0
    return vf[np.newaxis]


def load_image_data(rnflt_dir, bscan_dir, fname,
                    target_shape=(225, 225), n_bscans=N_BSCANS):
    """Load one patient and return the 12-channel tensor plus the raw RNFLT npz."""
    rnflt_npz = np.load(os.path.join(rnflt_dir, fname), allow_pickle=True)
    bscan_npz = np.load(os.path.join(bscan_dir, fname), allow_pickle=True)

    rnflt = rnflt_npz["rnflt"]
    rnflt = (rnflt - np.nanmean(rnflt)) / (np.nanstd(rnflt) + 1e-6)
    rnflt = cv2.resize(rnflt, target_shape)[np.newaxis]

    bscans = bscan_npz["bscans"]
    idxs = np.linspace(0, bscans.shape[2] - 1, n_bscans, dtype=int)
    slices = []
    for i in idxs:
        sl = bscans[:, :, i]
        sl = (sl - sl.min()) / (sl.max() - sl.min() + 1e-6)
        slices.append(cv2.resize(sl, target_shape))
    bscans = np.stack(slices, axis=0)

    if "tds" in rnflt_npz:
        vf = upsample_vf_to_size(vf_to_matrix(rnflt_npz["tds"]), target_shape)
    else:
        vf = np.zeros((1, *target_shape), dtype=np.float32)

    x = np.concatenate([rnflt, bscans, vf], axis=0)
    return torch.tensor(x, dtype=torch.float32), rnflt_npz


def paired_files(rnflt_dir, bscan_dir):
    return sorted(set(os.listdir(rnflt_dir)) & set(os.listdir(bscan_dir)))


class PretrainDataset(Dataset):
    """All patients. Returns (x, glaucoma_label, filename, raw_vf_vector)."""

    def __init__(self, rnflt_dir, bscan_dir,
                 target_shape=(225, 225), n_bscans=N_BSCANS):
        self.rnflt_dir = rnflt_dir
        self.bscan_dir = bscan_dir
        self.target_shape = target_shape
        self.n_bscans = n_bscans
        self.files = paired_files(rnflt_dir, bscan_dir)
        assert len(self.files) > 0, "No matching RNFLT/Bscan files found."
        print(f"Pretrain dataset: {len(self.files)} patients")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        x, npz = load_image_data(self.rnflt_dir, self.bscan_dir, fname,
                                 self.target_shape, self.n_bscans)
        glaucoma = torch.tensor(float(npz["glaucoma"]), dtype=torch.float32)
        if "tds" in npz:
            vf_vec = npz["tds"].astype(np.float32)
        else:
            vf_vec = np.zeros(52, dtype=np.float32)
        return x, glaucoma, fname, torch.tensor(vf_vec, dtype=torch.float32)


class FinetuneDataset(Dataset):
    """Patients with progression labels. Returns (x, progression, glaucoma, filename)."""

    def __init__(self, rnflt_dir, bscan_dir,
                 target_shape=(225, 225), n_bscans=N_BSCANS):
        self.rnflt_dir = rnflt_dir
        self.bscan_dir = bscan_dir
        self.target_shape = target_shape
        self.n_bscans = n_bscans
        self.files = []
        for f in paired_files(rnflt_dir, bscan_dir):
            npz = np.load(os.path.join(rnflt_dir, f), allow_pickle=True)
            if "progression" in npz and len(npz["progression"]) > 5:
                self.files.append(f)
        assert len(self.files) > 0, "No patients with progression labels found."
        print(f"Finetune dataset: {len(self.files)} patients")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        x, npz = load_image_data(self.rnflt_dir, self.bscan_dir, fname,
                                 self.target_shape, self.n_bscans)
        progression = torch.tensor(float(npz["progression"][5]), dtype=torch.float32)
        glaucoma = torch.tensor(float(npz["glaucoma"]), dtype=torch.float32)
        return x, progression, glaucoma, fname


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
class DenseNet121(nn.Module):
    def __init__(self, in_chans, pretrained=True):
        super().__init__()
        self.model = timm.create_model("densenet121", pretrained=pretrained,
                                       in_chans=in_chans, num_classes=1)

    def forward(self, x):
        return self.model(x).squeeze(1)


class LinearProbe(nn.Module):
    """Frozen DenseNet-121 backbone + one linear layer."""

    def __init__(self, in_chans):
        super().__init__()
        self.backbone = timm.create_model("densenet121", pretrained=True,
                                          in_chans=in_chans, num_classes=0)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.classifier = nn.Linear(self.backbone.num_features, 1)

    def forward(self, x):
        with torch.no_grad():
            feat = self.backbone(x)
        return self.classifier(feat).squeeze(1)


# -----------------------------------------------------------------------------
# Healthy eyes: local inward bulge on the B-scans
# -----------------------------------------------------------------------------
def extract_bscan_roi_mask(batch_x, n_bscans=N_BSCANS, threshold_bias=0.4):
    """Retina region mask per B-scan: CLAHE, Otsu, largest connected component."""
    bscans = batch_x[:, 1:1 + n_bscans]
    masks = []
    for b in range(bscans.shape[0]):
        sample_masks = []
        for s in range(n_bscans):
            img = bscans[b, s].cpu().numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-6)
            img = (img * 255).astype(np.uint8)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img = cv2.GaussianBlur(clahe.apply(img), (5, 5), 0)

            try:
                from skimage.filters import threshold_otsu
                otsu = threshold_otsu(img)
            except Exception:
                otsu = np.percentile(img, 50)
            mask = (img > int(otsu * threshold_bias)).astype(np.uint8) * 255

            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if n_labels > 1:
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                mask = (labels == largest).astype(np.uint8) * 255
            else:
                mask = np.zeros_like(mask)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            sample_masks.append(mask.astype(np.float32) / 255.0)
        masks.append(np.stack(sample_masks, axis=0))
    return torch.tensor(np.stack(masks), dtype=torch.float32, device=batch_x.device)


def local_glaucoma_bulge_batch(x, roi_masks, n_bscans=N_BSCANS,
                               radius_ratio=0.22, strength_range=(0.7, 0.7)):
    """Warp each B-scan around a random point inside its ROI (inward bulge)."""
    B, _, H, W = x.shape
    bscan = x[:, 1:1 + n_bscans].clone()

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device),
                            torch.linspace(-1, 1, W, device=x.device),
                            indexing="ij")
    base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)

    warped_layers = []
    for s in range(n_bscans):
        img = bscan[:, s:s + 1]
        mask = roi_masks[:, s:s + 1]

        cx = torch.empty(B, 1, 1, device=x.device).uniform_(-0.9, 0.9)
        cy = torch.empty(B, 1, 1, device=x.device).uniform_(-1.0, 1.0)
        for b in range(B):
            ys, xs = torch.nonzero(mask[b, 0], as_tuple=True)
            if len(xs) == 0:
                cx[b] = 0
                cy[b] = 0
            else:
                cx[b] = 2 * (torch.randint(xs.min(), xs.max() + 1, (1,)) / (W - 1)) - 1
                cy[b] = 2 * (torch.randint(ys.min(), ys.max() + 1, (1,)) / (H - 1)) - 1

        dx = base_grid[..., 0] - cx
        dy = base_grid[..., 1] - cy
        weight = torch.exp(-(dx ** 2 + dy ** 2) / ((radius_ratio * 2) ** 2))
        strength = torch.empty(B, 1, 1, device=x.device).uniform_(*strength_range)
        scale = 1 - strength * weight

        grid = base_grid.clone()
        grid[..., 0] = cx + dx * scale
        grid[..., 1] = cy + dy * scale
        warped = F.grid_sample(img, grid, mode="bilinear",
                               padding_mode="border", align_corners=True)
        warped_layers.append(img * (1 - mask) + warped * mask)

    out = x.clone()
    out[:, 1:1 + n_bscans] = torch.cat(warped_layers, dim=1)
    return out


# -----------------------------------------------------------------------------
# Glaucomatous eyes: VF-guided progressive scotoma degradation (VFPSD)
#
# A diseased VF already shows where damage exists. We simulate progression by
# expanding existing scotomas along the arcuate nerve-fibre bundles, scaled by
# baseline severity. Two independent expansions form a positive pair.
#   D1  scotoma mask from the most depressed VF locations
#   D2  scotoma boundary, weighted by an arcuate-bundle prior
#   D3  stochastic, severity-scaled expansion
#   D4  Gaussian smoothing
#   D5  depress the VF in the expanded region (values are never increased)
# -----------------------------------------------------------------------------
def build_arcuate_weight_map(H=225, W=225):
    """Weight map that peaks along the superior and inferior arcuate bundles
    (parabolic arcs around the optic disc position)."""
    xs = np.linspace(-1, 1, W)
    ys = np.linspace(-1, 1, H)
    XX, YY = np.meshgrid(xs, ys)

    x_disc = 0.30
    curvature = 1.8
    sigma = 0.20

    y_sup = curvature * (XX - x_disc) ** 2 - 0.35
    y_inf = -y_sup
    w_sup = np.exp(-np.abs(YY - y_sup) ** 2 / (2 * sigma ** 2))
    w_inf = np.exp(-np.abs(YY - y_inf) ** 2 / (2 * sigma ** 2))

    w = np.maximum(w_sup, w_inf).astype(np.float32)
    return (w - w.min()) / (w.max() - w.min() + 1e-6)


ARCUATE_MAP_225 = build_arcuate_weight_map(225, 225)


def scotoma_mask_from_vf(vf, percentile=40, fallback_percentile=25, min_fraction=0.02):
    """D1: binary mask of the most depressed non-zero VF pixels.
    Returns (mask, threshold, non_zero_values)."""
    values = vf[vf != 0]
    threshold = np.percentile(values, percentile)
    mask = ((vf < threshold) & (vf != 0)).astype(np.float32)
    if mask.mean() < min_fraction:
        threshold = np.percentile(values, fallback_percentile)
        mask = ((vf < threshold) & (vf != 0)).astype(np.float32)
    return mask, threshold, values


def expansion_zone_from_mask(scotoma_mask, arcuate_map):
    """D2: ring around the scotoma, weighted by the arcuate prior, scaled to [0, 1]."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(scotoma_mask, kernel, iterations=1)
    boundary = (dilated - scotoma_mask).clip(0, 1)
    zone = boundary * (0.5 + 0.5 * arcuate_map)
    if zone.max() > 0:
        return zone / zone.max()
    return dilated


def expand_scotoma(vf, scotoma_mask, expansion_zone, sev_norm,
                   base_expansion_range=(0.06, 0.18),
                   smooth_sigma_range=(8.0, 18.0)):
    """D3-D5: produce one degraded VF view. Returns (view, info_dict)."""
    H, W = vf.shape

    # D3: expansion probability grows with baseline severity
    lo = base_expansion_range[0] * (1.0 + sev_norm)
    hi = base_expansion_range[1] * (1.0 + sev_norm)
    magnitude = np.random.uniform(lo, hi)
    rand = np.random.uniform(0, 1, (H, W)).astype(np.float32)
    new_pixels = (rand < magnitude * expansion_zone).astype(np.float32)

    # D4: smooth into a realistic scotoma shape
    sigma = np.random.uniform(*smooth_sigma_range)
    smooth = ndimage.gaussian_filter(new_pixels, sigma=sigma)
    if smooth.max() > 0:
        smooth = smooth / smooth.max()

    # D5: depress the VF outside the existing scotoma, never above the original
    depth = np.random.uniform(0.05, 0.20) * (1.0 + sev_norm)
    view = vf - depth * smooth * (1 - scotoma_mask)
    view = np.minimum(vf, view)
    view[vf == 0] = 0.0

    info = {"magnitude": magnitude, "pixels": new_pixels, "smooth": smooth,
            "sigma": sigma, "depth": depth}
    return view, info


def vfpsd_scotoma_expansion_batch(x, vf_severity=None, n_bscans=N_BSCANS):
    """Apply VFPSD to the VF channel (index 1 + n_bscans) of every sample in x.
    RNFLT and B-scan channels are left unchanged."""
    B, _, H, W = x.shape
    vf_ch = 1 + n_bscans
    out = x.clone()
    arcuate = ARCUATE_MAP_225 if H == 225 else build_arcuate_weight_map(H, W)

    for b in range(B):
        vf = x[b, vf_ch].cpu().numpy()
        if len(vf[vf != 0]) < 5:
            continue  # no VF data for this sample

        mask, threshold, values = scotoma_mask_from_vf(vf)
        zone = expansion_zone_from_mask(mask, arcuate)

        if vf_severity is not None:
            severity = float(vf_severity[b].cpu())
        elif (values < threshold).any():
            severity = float(-values[values < threshold].mean())
        else:
            severity = 0.3
        sev_norm = min(1.0, max(0.0, severity / 20.0))  # 20 dB ~ severe loss

        view, _ = expand_scotoma(vf, mask, zone, sev_norm)
        out[b, vf_ch] = torch.tensor(view, dtype=torch.float32, device=x.device)

    return out


# -----------------------------------------------------------------------------
# Pretraining
# -----------------------------------------------------------------------------
def contrastive_loss(z1, z2, z_orig, temperature=0.05):
    """Positives: the two augmented views. Negative anchor: the original."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    z_orig = F.normalize(z_orig, dim=1)
    pos = F.cosine_similarity(z1, z2, dim=1)
    neg1 = F.cosine_similarity(z1, z_orig, dim=1)
    neg2 = F.cosine_similarity(z2, z_orig, dim=1)
    loss = -torch.log(
        torch.exp(pos / temperature)
        / (torch.exp(pos / temperature)
           + torch.exp(neg1 / temperature)
           + torch.exp(neg2 / temperature)))
    return loss.mean()


def vf_severity_from_vectors(vf_vectors):
    """Mean magnitude of the negative TD values for each sample (default 3.0 dB)."""
    severity = []
    for vec in vf_vectors:
        neg = vec[vec < 0]
        severity.append(float(-neg.mean()) if len(neg) > 0 else 3.0)
    return torch.tensor(severity, dtype=torch.float32, device=vf_vectors.device)


def pretrain_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0.0

    for x, glaucoma, _fname, vf_vec in loader:
        x = x.to(device)
        glaucoma = glaucoma.to(device)
        x0 = x.clone()
        view1 = x0.clone()
        view2 = x0.clone()

        # Healthy eyes: two independent inward bulges on the B-scans
        healthy = torch.where(glaucoma == 0)[0]
        if len(healthy) > 0:
            roi = extract_bscan_roi_mask(x0[healthy])
            view1[healthy] = local_glaucoma_bulge_batch(x0[healthy], roi)
            view2[healthy] = local_glaucoma_bulge_batch(x0[healthy], roi)

        # Glaucomatous eyes: two independent VFPSD views
        diseased = torch.where(glaucoma == 1)[0]
        if len(diseased) > 0:
            severity = vf_severity_from_vectors(vf_vec[diseased].to(device))
            view1[diseased] = vfpsd_scotoma_expansion_batch(x0[diseased], severity)
            view2[diseased] = vfpsd_scotoma_expansion_batch(x0[diseased], severity)

        optimizer.zero_grad()
        z_orig = model.model.forward_features(x0)
        z1 = model.model.forward_features(view1)
        z2 = model.model.forward_features(view2)
        loss = contrastive_loss(z1.reshape(z1.shape[0], -1),
                                z2.reshape(z2.shape[0], -1),
                                z_orig.reshape(z_orig.shape[0], -1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


# -----------------------------------------------------------------------------
# Fine-tuning and evaluation
# -----------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        x = batch[0].to(device)
        probs.extend(torch.sigmoid(model(x)).cpu().numpy().tolist())
        labels.extend(batch[1].numpy().tolist())
    return np.array(labels), np.array(probs)


def evaluate(model, loader):
    """Accuracy and AUC-ROC."""
    y_true, y_prob = predict(model, loader)
    acc = accuracy_score(y_true, (y_prob > 0.5).astype(int))
    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc_roc = float("nan")
    return acc, auc_roc


def evaluate_full(model, loader):
    """Accuracy, sensitivity, specificity, F1, AUC-ROC and AUPRC."""
    y_true, y_prob = predict(model, loader)
    y_pred = (y_prob > 0.5).astype(int)

    if len(np.unique(y_true)) > 1:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc_roc = float("nan")
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        auprc = auc(recall, precision)
    except Exception:
        auprc = float("nan")

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_roc": auc_roc,
        "auprc": auprc,
    }


def create_ssl_linear_probe(ssl_model, in_chans):
    """Linear probe whose frozen backbone comes from the pretrained model."""
    probe = LinearProbe(in_chans).to(device)
    try:
        probe.backbone.load_state_dict(
            {k.replace("model.", ""): v for k, v in ssl_model.model.state_dict().items()},
            strict=False)
    except Exception as e:
        print(f"  Warning: backbone transfer failed: {e}")
    for p in probe.backbone.parameters():
        p.requires_grad = False
    return probe


@torch.no_grad()
def extract_embeddings(model, loader):
    model.eval()
    features, labels = [], []
    for batch in loader:
        x = batch[0].to(device)
        try:
            feat = model.model.forward_features(x)
        except AttributeError:
            feat = model.forward_features(x)
        features.append(feat.mean(dim=[2, 3]).cpu().numpy())
        labels.extend(batch[1].numpy())
    return np.concatenate(features, axis=0), np.array(labels)


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
def plot_tsne(features, labels, title, save_path):
    points = TSNE(n_components=2, random_state=SEED).fit_transform(features)
    fig, ax = plt.subplots(figsize=(6, 6))
    for c, color, name in [(0, "#4C9BE8", "Stable"), (1, "#E8744C", "Progressor")]:
        idx = labels == c
        ax.scatter(points[idx, 0], points[idx, 1], c=color, label=name,
                   alpha=0.7, s=40, edgecolors="none")
    ax.legend(frameon=True, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_loss_curve(losses, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(losses) + 1), losses, color="#4C9BE8", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_finetune_curves(accs, aucs, title, save_path):
    epochs = range(1, len(accs) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, color, name in [(axes[0], accs, "#4C9BE8", "Accuracy"),
                                    (axes[1], aucs, "#E8744C", "AUC-ROC")]:
        ax.plot(epochs, values, color=color, linewidth=2, marker="o", ms=4)
        ax.set_title(f"{name} per epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_metrics_table(metrics, title, save_path):
    keys = ["accuracy", "sensitivity", "specificity", "f1", "auc_roc", "auprc"]
    headers = ["Accuracy", "Sensitivity", "Specificity", "F1-Score", "AUC-ROC", "AUPRC"]
    values = [f"{metrics.get(k, float('nan')):.4f}" for k in keys]

    fig, ax = plt.subplots(figsize=(9, 2.2))
    ax.axis("off")
    table = ax.table(cellText=[values], colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2C5F8A")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#EAF3FB")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=16)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# VFPSD step-by-step visualisation
# -----------------------------------------------------------------------------
def _norm01(arr):
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return arr * 0.0
    return (arr - lo) / (hi - lo)


def _vf_display(vf):
    """Map TD values (-35..5 dB) to 0..1 for the RdYlGn colormap; blank where 0."""
    shown = vf.copy()
    shown[shown == 0] = np.nan
    return (np.clip(shown, -35, 5) + 35) / 40


def find_sick_sample(rnflt_dir, bscan_dir):
    """First glaucomatous sample with a clearly visible scotoma, else any glaucomatous one."""
    files = paired_files(rnflt_dir, bscan_dir)
    fallback = None
    for f in files:
        npz = np.load(os.path.join(rnflt_dir, f), allow_pickle=True)
        if int(npz["glaucoma"]) == 1 and "tds" in npz:
            if fallback is None:
                fallback = f
            if (npz["tds"] < -3.0).mean() > 0.15:
                return f
    return fallback


def visualise_vfpsd_steps(rnflt_dir, bscan_dir):
    print("Generating VFPSD visualisations...")
    fname = find_sick_sample(rnflt_dir, bscan_dir)
    if fname is None:
        print("  No glaucomatous sample with VF data found, skipping.")
        return
    print(f"  Using sample: {fname}")

    npz = np.load(os.path.join(rnflt_dir, fname), allow_pickle=True)
    vf_vec = npz["tds"].astype(np.float32)
    vf = upsample_vf_to_size(vf_to_matrix(vf_vec), (225, 225))[0]
    H, W = vf.shape

    # D1 / D2
    mask, threshold, values = scotoma_mask_from_vf(vf)
    arcuate = build_arcuate_weight_map(H, W)
    zone = expansion_zone_from_mask(mask, arcuate)

    below = values[values < threshold]
    severity = float(-below.mean()) if len(below) > 0 else 3.0
    sev_norm = min(1.0, max(0.0, severity / 20.0))
    print(f"  VF severity: {severity:.2f} dB (normalised {sev_norm:.3f})")

    # D3-D5, two independent views
    np.random.seed(123)
    view1, info1 = expand_scotoma(vf, mask, zone, sev_norm)
    np.random.seed(456)
    view2, info2 = expand_scotoma(vf, mask, zone, sev_norm)

    steps = [
        ("D0", "Original VF map", "Total deviation (red = damaged, green = healthy)",
         _vf_display(vf), "RdYlGn", True),
        ("D1", "Scotoma mask", f"Damaged pixels (TD < {threshold:.1f}), {int(mask.sum())} px",
         mask, "hot", False),
        ("D2a", "Arcuate weight map", "Superior and inferior nerve-bundle arcs",
         arcuate, "YlOrRd", False),
        ("D2b", "Expansion zone", "Scotoma boundary x arcuate weight",
         zone, "plasma", False),
        ("D3", "Stochastic expansion", f"Random sampling in the zone (mag={info1['magnitude']:.3f})",
         info1["pixels"], "Purples", False),
        ("D4", "Gaussian smoothing", f"Smooth scotoma shape (sigma={info1['sigma']:.1f} px)",
         info1["smooth"], "Blues", False),
        ("D5 v1", "Degraded VF, view 1", f"Depression depth = {info1['depth']:.3f}",
         _vf_display(view1), "RdYlGn", True),
        ("D5 v2", "Degraded VF, view 2", f"Independent view (sigma={info2['sigma']:.1f} px, depth={info2['depth']:.3f})",
         _vf_display(view2), "RdYlGn", True),
    ]

    def draw(ax, img, cmap, is_vf):
        if is_vf:
            ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=0, vmax=1,
                      interpolation="nearest")
        else:
            ax.imshow(_norm01(img), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.axis("off")

    # One image per step
    for i, (label, title, subtitle, img, cmap, is_vf) in enumerate(steps, start=1):
        fig, ax = plt.subplots(figsize=(5, 5))
        draw(ax, img, cmap, is_vf)
        ax.set_title(f"{label}: {title}\n{subtitle}", fontsize=9, fontweight="bold", pad=8)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"vfpsd_step{i:02d}.png"),
                    dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Pipeline overview (2 rows x 4 columns, arrows between steps)
    fig = plt.figure(figsize=(22, 9))
    fig.patch.set_facecolor("#0D1117")
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.08,
                           left=0.03, right=0.97, top=0.88, bottom=0.05)
    axes = []
    for i, (label, title, subtitle, img, cmap, is_vf) in enumerate(steps):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        draw(ax, img, cmap, is_vf)
        ax.set_title(f"{title}\n{subtitle}", fontsize=8.5, fontweight="bold",
                     color="white", pad=5)
        ax.text(0.03, 0.97, label, transform=ax.transAxes, fontsize=10,
                color="yellow", fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.7))
        axes.append(ax)

    for i in list(range(0, 3)) + list(range(4, 7)):
        src, dst = axes[i].get_position(), axes[i + 1].get_position()
        y = (src.y0 + src.y1) / 2
        fig.patches.append(FancyArrowPatch(
            (src.x1 + 0.002, y), (dst.x0 - 0.002, y), transform=fig.transFigure,
            arrowstyle="-|>", color="#FF6B6B", lw=2.5, mutation_scale=16, clip_on=False))

    fig.suptitle(f"VFPSD pipeline (sample severity: {severity:.1f} dB)",
                 fontsize=12, fontweight="bold", color="white", y=0.96)
    fig.savefig(os.path.join(RESULTS_DIR, "vfpsd_pipeline.png"), dpi=160,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Before / after
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.patch.set_facecolor("#0D1117")
    panels = [
        ("Original VF", "#4C9BE8", _vf_display(vf), None),
        ("View 1 (VFPSD)", "#E8744C", _vf_display(view1), view1 - vf),
        ("View 2 (VFPSD)", "#4CE89B", _vf_display(view2), view2 - vf),
    ]
    for ax, (title, color, img, diff) in zip(axes, panels):
        ax.imshow(np.ma.masked_invalid(img), cmap="RdYlGn", vmin=0, vmax=1,
                  interpolation="nearest")
        if diff is not None:
            changed = diff < -0.01
            overlay = np.zeros((H, W, 4), dtype=np.float32)
            overlay[changed, 2] = 0.8
            overlay[changed, 3] = 0.55
            ax.imshow(overlay)
            ax.text(0.02, 0.02, f"{int(changed.sum())} px depressed",
                    transform=ax.transAxes, fontsize=8.5, color="cyan", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.6))
        ax.set_title(title, fontsize=11, fontweight="bold", color=color, pad=6)
        ax.axis("off")
    fig.suptitle("VFPSD before and after (blue = newly depressed pixels)",
                 fontsize=11, fontweight="bold", color="white", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "vfpsd_before_after.png"), dpi=180,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved to {RESULTS_DIR}")


# -----------------------------------------------------------------------------
# Training pipeline: pretrain -> linear probe -> full fine-tune
# -----------------------------------------------------------------------------
def run_pipeline(tag, in_chans, pretrain_loader, ft_train_loader, ft_test_loader,
                 results, model_class=DenseNet121):
    label_lp = f"{tag}_lp"
    label_ft = f"{tag}_ft"
    pretrain_key = f"{tag}_pretrain_done"
    criterion = nn.BCEWithLogitsLoss()

    model = model_class(in_chans).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)

    # Pretraining
    if pretrain_key not in results:
        print(f"\n{tag}: pretraining")
        start, extra = load_ckpt(f"{tag}_pretrain", model, optimizer)
        losses = extra.get("losses", [])
        for epoch in range(start + 1, PRETRAIN_EPOCHS + 1):
            loss = pretrain_one_epoch(model, pretrain_loader, optimizer)
            losses.append(loss)
            print(f"  [{tag}] epoch {epoch}/{PRETRAIN_EPOCHS} loss={loss:.4f}")
            save_ckpt(f"{tag}_pretrain", model, optimizer, epoch, extra={"losses": losses})
        plot_loss_curve(losses, f"{tag} pretraining loss",
                        os.path.join(RESULTS_DIR, f"loss_{tag}_pretrain.png"))
        results[pretrain_key] = True
        save_results_so_far(results)
    else:
        print(f"\n{tag}: pretraining already done, loading checkpoint")
        load_ckpt(f"{tag}_pretrain", model, optimizer)

    # Linear probe
    if label_lp not in results:
        print(f"\n{tag}: linear probe")
        probe = create_ssl_linear_probe(model, in_chans)
        opt_lp = torch.optim.AdamW(probe.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
        start, extra = load_ckpt(f"{tag}_lp", probe, opt_lp)
        accs, aucs = extra.get("accs", []), extra.get("aucs", [])
        for epoch in range(start + 1, FINETUNE_EPOCHS + 1):
            loss = train_one_epoch(probe, ft_train_loader, opt_lp, criterion)
            acc, auc_val = evaluate(probe, ft_test_loader)
            accs.append(acc)
            aucs.append(auc_val)
            print(f"  LP epoch {epoch}/{FINETUNE_EPOCHS} "
                  f"loss={loss:.4f} acc={acc:.4f} auc={auc_val:.4f}")
            save_ckpt(f"{tag}_lp", probe, opt_lp, epoch, extra={"accs": accs, "aucs": aucs})

        plot_finetune_curves(accs, aucs, f"{tag} linear probe",
                             os.path.join(RESULTS_DIR, f"curves_{tag}_lp.png"))
        metrics = evaluate_full(probe, ft_test_loader)
        print(f"\n  [linear probe metrics] {tag}")
        for k, v in metrics.items():
            print(f"    {k:<12}: {v:.4f}")
        plot_metrics_table(metrics, f"{tag} linear probe metrics",
                           os.path.join(RESULTS_DIR, f"metrics_{tag}_lp.png"))
        results[label_lp] = (metrics["accuracy"], metrics["auc_roc"])
        results[f"{tag}_lp_metrics"] = metrics
        save_results_so_far(results)

        feats, labels = extract_embeddings(model, ft_test_loader)
        plot_tsne(feats, labels, f"t-SNE: {tag}",
                  os.path.join(RESULTS_DIR, f"tsne_{tag}.png"))
    else:
        print(f"{tag}: linear probe already done, skipping")

    # Full fine-tuning
    if label_ft not in results:
        print(f"\n{tag}: full fine-tuning")
        opt_ft = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
        start, extra = load_ckpt(f"{tag}_finetune", model, opt_ft)
        accs, aucs = extra.get("accs", []), extra.get("aucs", [])
        for epoch in range(start + 1, FINETUNE_EPOCHS + 1):
            loss = train_one_epoch(model, ft_train_loader, opt_ft, criterion)
            acc, auc_val = evaluate(model, ft_test_loader)
            accs.append(acc)
            aucs.append(auc_val)
            print(f"  FT epoch {epoch}/{FINETUNE_EPOCHS} "
                  f"loss={loss:.4f} acc={acc:.4f} auc={auc_val:.4f}")
            save_ckpt(f"{tag}_finetune", model, opt_ft, epoch,
                      extra={"accs": accs, "aucs": aucs})

        plot_finetune_curves(accs, aucs, f"{tag} full fine-tuning",
                             os.path.join(RESULTS_DIR, f"curves_{tag}_ft.png"))
        metrics = evaluate_full(model, ft_test_loader)
        print(f"\n  [fine-tune metrics] {tag}")
        for k, v in metrics.items():
            print(f"    {k:<12}: {v:.4f}")
        plot_metrics_table(metrics, f"{tag} full fine-tuning metrics",
                           os.path.join(RESULTS_DIR, f"metrics_{tag}_ft.png"))
        results[label_ft] = (metrics["accuracy"], metrics["auc_roc"])
        results[f"{tag}_ft_metrics"] = metrics
        save_results_so_far(results)
    else:
        print(f"{tag}: fine-tuning already done, skipping")

    return results, model


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
def save_summary(results, tag):
    txt_path = os.path.join(RESULTS_DIR, "results_summary.txt")
    with open(txt_path, "a") as f:
        f.write("\n" + "=" * 60 + f"\n{tag} results\n" + "=" * 60 + "\n")
        for key, name in [(f"{tag}_lp_metrics", "Linear probe"),
                          (f"{tag}_ft_metrics", "Full fine-tuning")]:
            if key in results:
                f.write(f"\n{name}\n")
                for k, v in results[key].items():
                    f.write(f"  {k:<12}: {v:.4f}\n")
    print(f"Summary appended to {txt_path}")

    entries = {k: v for k, v in results.items() if isinstance(v, tuple)}
    if not entries:
        return
    names = list(entries)
    accs = [v[0] for v in entries.values()]
    aucs = [v[1] for v in entries.values()]
    colors = ["#FF6B6B" if tag in n else "#4C9BE8" for n in names]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(names) * 2.4), 6))
    for ax, values, title in [(axes[0], accs, "Accuracy"), (axes[1], aucs, "AUC-ROC")]:
        ax.bar(x, values, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(handles=[mpatches.Patch(color="#FF6B6B", label=tag),
                            mpatches.Patch(color="#4C9BE8", label="other")], fontsize=9)
    fig.suptitle("Glaucoma progression prediction", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "comparison_chart.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    TAG = "vfpsd"

    finetune_dataset = FinetuneDataset(RNFLT_DIR, BSCAN_DIR)
    train_size = int(0.8 * len(finetune_dataset))
    test_size = len(finetune_dataset) - train_size
    train_ds, test_ds = random_split(
        finetune_dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(SEED))
    ft_train_loader = DataLoader(train_ds, batch_size=4, shuffle=True,
                                 num_workers=4, pin_memory=True)
    ft_test_loader = DataLoader(test_ds, batch_size=4, shuffle=False,
                                num_workers=4, pin_memory=True)

    pretrain_dataset = PretrainDataset(RNFLT_DIR, BSCAN_DIR)
    pretrain_loader = DataLoader(pretrain_dataset, batch_size=4, shuffle=True,
                                 num_workers=4, pin_memory=True)

    in_chans = pretrain_dataset[0][0].shape[0]  # 12
    print(f"in_chans={in_chans} | finetune train={train_size} test={test_size} | "
          f"pretrain total={len(pretrain_dataset)}")

    results = load_results_so_far()

    if not results.get("vis_done", False):
        visualise_vfpsd_steps(RNFLT_DIR, BSCAN_DIR)
        results["vis_done"] = True
        save_results_so_far(results)

    results, model = run_pipeline(TAG, in_chans, pretrain_loader,
                                  ft_train_loader, ft_test_loader, results)
    save_summary(results, TAG)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    header = f"{'Metric':<14}{'Linear probe':>14}{'Fine-tune':>14}"
    print(header)
    print("-" * len(header))
    lp = results.get(f"{TAG}_lp_metrics", {})
    ft = results.get(f"{TAG}_ft_metrics", {})
    for k in ["accuracy", "sensitivity", "specificity", "f1", "auc_roc", "auprc"]:
        lp_v = f"{lp[k]:.4f}" if k in lp else "N/A"
        ft_v = f"{ft[k]:.4f}" if k in ft else "N/A"
        print(f"{k:<14}{lp_v:>14}{ft_v:>14}")
    print(f"\nOutputs saved to: {RESULTS_DIR}")
