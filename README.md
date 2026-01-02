# TCGA Multi-Omic VAE Analysis

**Representing TCGA PanCancer multi-omic data using Variational Autoencoders**

An analysis notebook comparing three deep generative models for learning latent representations of multi-modal cancer genomics data from The Cancer Genome Atlas (TCGA).

## Overview

This project demonstrates the application of variational autoencoders to integrate high-dimensional multi-omic data (4 modalities, 27,000+ features) into compact, interpretable latent representations.

**Main Analysis**: Open `notebooks/TCGA_VAEs.ipynb` to see the complete analysis with all code, visualizations, and results.

**Models Compared**:
- **Autoencoder (AE)** - Standard bottleneck architecture
- **Variational Autoencoder (VAE)** - Probabilistic with KL divergence  
- **MOVE-style VAE** - Advanced VAE with per-modality reconstruction weighting

## Project Structure

```
tcga_vae_analysis/
├── notebooks/
│   └── TCGA_VAEs.ipynb              # Main analysis notebook (all code + results)
├── code/
│   ├── vae_models.py                    # Model classes & training functions
├── datasets/
│   └── raw/                         # TCGA data files
├── results/
│   ├── embeddings/                  # Learned latent representations
│   ├── figures/                     # Plots & visualizations
│   └── models/                      # Trained model checkpoints
└── README.md
```

## Quick Start

### 1. Prepare Data

Download TCGA data from [GDC Portal](https://portal.gdc.cancer.gov) and add files to `data/raw/`:

**Expected structure**:
```
data/raw/
├── pancan_pcawg_2020/
│   ├── data_clinical_patient.txt
│   ├── data_clinical_sample.txt
│   ├── data_mrna_seq_fpkm_zscores_ref_all_samples.txt
│   ├── data_mutations.txt
│   └── data_cna.txt
└── genesets/
    ├── c6.all.v2022.1.Hs.json
    ├── h.all.v2022.1.Hs.json
    ├── CRISPRInferredCommonEssentials.csv
    └── OT-MONDO_0004992-Cancer-Associations.json
```

### 2. Run the Notebook

```bash
jupyter notebook notebooks/TCGA_VAEs_Analysis.ipynb
```

## Data

### TCGA PanCancer Dataset

- **Source**: [GDC Portal](https://portal.gdc.cancer.gov)
- **Samples**: 1,200+ primary tumors across 20+ cancer types
- **Modalities**:
  - **Clinical**: 16 features (age, stage, smoking history, TMB)
  - **Mutations**: 981 genes (binary)
  - **Expression**: 12,482 genes (high-variance filtered)
  - **CNA**: 15,792 genes (amplification/deletion)

### Gene Sets

- **MSigDB**: Oncogenic and hallmark pathway signatures
- **DepMap**: Common essential genes
- **OpenTargets**: Cancer-associated genes

## What's in the Notebook?

The main analysis notebook (`notebooks/TCGA_VAEs_Analysis.ipynb`) contains:

1. **Data Loading & Preprocessing** - Load TCGA files, parse clinical stages, filter features
2. **Model Implementations** - Define three autoencoder variants
3. **Training** - Train each model with KL warm-up scheduling
4. **Evaluation** - Compute reconstruction metrics, visualize latent spaces
5. **Downstream Analysis** - Benchmark representations on cancer type classification
6. **Visualization** - UMAP plots, feature importance, embedding quality

## Helper Functions

The `code/` folder contains reusable Python functions imported by the notebook:

- **`vae_models.py`** - AutoEncoder, VAE, and MOVE-VAE classes + training loops

## Model Architecture

### Input Modalities
- Clinical (16 dims) → Linear encoder
- Mutations (981 dims) → Dense encoder  
- Expression (12,482 dims) → Dense encoder
- CNA (15,792 dims) → Dense encoder

### Shared Bottleneck
- 128-dimensional latent space
- Reparameterization trick (VAE)
- Per-modality decoders for reconstruction

## Results

The notebook generates outputs saved in `results/`:

- **Embeddings**: Latent representations (CSV)
- **Figures**: UMAP plots, training curves, reconstruction metrics
- **Models**: PyTorch checkpoint files

## References

- Allesøe et al. (2023) - MOVE: Multi-omic Variational Encoding
- GDC Portal - The Cancer Genome Atlas (TCGA) data
- MSigDB - Molecular Signature Database