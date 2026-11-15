# DBAT: A Dual-Branch Boundary-Aware Transformer and Benchmark for Brain Tumour Edge Detection in MRI

This repository accompanies the paper *"A Dual-Branch Boundary-Aware Transformer and Benchmark for Brain Tumour Edge Detection in MRI"* (Fosu Nimako, Osei Gyen, Hayfron-Acquah). It provides the model, loss, training and evaluation code, the exact patient-level data split, and the per-slice prediction file underlying every reported table and figure, so that the benchmark is fully reproducible.

## What this study does

The task is **boundary edge detection** — recovering the thin contour of a brain tumour in MRI — not region segmentation of the filled tumour. On TCGA-LGG we compare eight configurations (three classical operators; U-Net, Swin-FPN and a bottleneck-hybrid baseline; and the proposed DBAT under two losses) under one **patient-level** split and a common protocol, with all significance tested across the 17 test **patients**.

## Repository contents

| Path | Description |
|---|---|
| `dbat.py` | DBAT model and the Cross-Scale Boundary Attention Fusion (CBAF) module |
| `bwfd_loss.py` | Boundary-Weighted Focal Dice loss (focal + Dice + connectivity) |
| `models.py` | Baselines: classical detectors, U-Net, Swin-FPN, Hybrid |
| `dataset.py`, `preprocessing.py` | Data loading, grayscale compositing, boundary-map generation |
| `metrics.py` | Precision/Recall/F1/IoU/Dice and the metric tracker |
| `train.py`, `train_dbat.py` | Training entry points |
| `evaluate.py`, `evaluate_dbat.py` | Evaluation entry points |
| `export_eval.py` | One-run export of per-slice predictions and metrics (the verified results file) |
| `config.yaml` | Full experiment configuration (hyper-parameters, loss weights) |
| `requirements.txt` | Python dependencies |
| **`patient_splits.csv`** | **The exact patient ID → partition (train/val/test) assignment** |
| **`per_slice_metrics.csv`** | **Per-slice predictions and metrics for all models (underlies every table/figure)** |
| `verified_results.json` | Consolidated pooled, per-image, patient-level and stratified results |

## Data

The underlying images are the public TCGA-LGG (Buda/Mazurowski) brain-MRI collection — 3,929 slices from 110 patients. Download the raw data from its original source (not redistributed here) and place it under `data/raw/kaggle_3m/`.

**Split (patient-level, seed 42):** 77 train / 16 validation / 17 test patients (2,714 / 615 / 600 slices). The exact assignment is in `patient_splits.csv`; all slices of a patient stay in one partition.

## Reproducing the results

```bash
pip install -r requirements.txt

# 1. Preprocess raw TIFFs → 224x224 grayscale composites + boundary maps + splits
python preprocessing.py --config config.yaml

# 2. Train each model (checkpoints selected on validation IoU)
python train.py      --config config.yaml --model unet
python train.py      --config config.yaml --model swin
python train.py      --config config.yaml --model hybrid
python train_dbat.py --config config.yaml --loss combined   # BCE+Dice
python train_dbat.py --config config.yaml --loss bwfd        # proposed

# 3. Export per-slice predictions and metrics (the single verified results file)
python export_eval.py --config config.yaml
#    -> results/per_slice_metrics.csv, results/predictions.npz

# 4. All tables, figures and significance tests derive from per_slice_metrics.csv
```

Evaluation uses a fixed sigmoid threshold of 0.5 (set a priori). Aggregate numbers are **pooled** (micro) over all 600 test slices; significance is the patient-level two-sided Wilcoxon signed-rank test with Holm correction and cluster-bootstrap confidence intervals.

## Citation

If you use this benchmark or code, please cite the paper (full reference to be added on publication).

## License

Code released under the MIT License. The TCGA-LGG imaging data is governed by its own original license/terms.
