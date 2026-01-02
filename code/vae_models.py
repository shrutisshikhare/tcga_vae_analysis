import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os, sys, json, re

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

import umap
import xgboost as xgb

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
### data preparation
# ---------------------------------------------------------------------------

def prepare_multiomic_data(clinical, mutation, expression, cna):
    """
    Merge 4 TCGA multi-omic feature tables by row (samples).
    Standardize each omic block separately, then concatenate.
    
    Returns:
        merged: (n_samples, n_total_features) numpy array with standardized features
        idx: Dictionary with feature index boundaries for each modality
    """
    scalers = {}
    blocks = {}
    
    # Standardize each modality independently
    for name, df in {
        "clinical": clinical,
        "mutation": mutation,
        "expression": expression,
        "cna": cna
    }.items():
        scaler = StandardScaler()
        blocks[name] = scaler.fit_transform(df.values)
        scalers[name] = scaler

    # Concatenate all modalities
    merged = np.concatenate([
        blocks["clinical"],
        blocks["mutation"],
        blocks["expression"],
        blocks["cna"]
    ], axis=1)

    # Track feature boundaries for each modality
    idx = {}
    current_pos = 0
    for name in ["clinical", "mutation", "expression", "cna"]:
        start = current_pos
        end = current_pos + blocks[name].shape[1]
        idx[name] = (start, end)
        current_pos = end

    return merged.astype(np.float32), idx


# Prepare merged data
print("Preparing multi-omic data matrix...")
merged, idx = prepare_multiomic_data(clinical_mtx, mutation_mtx, expression_mtx, cna_mtx)

print(f"✓ Merged data shape: {merged.shape}")
print(f"\nModality index boundaries:")
for modality, (start, end) in idx.items():
    print(f"  {modality:12s}: [{start:5d}, {end:5d}) = {end-start:5d} features")

# ---------------------------------------------------------------------------
### Autoencoders
# ---------------------------------------------------------------------------
### 3.1 MultiOmicAutoencoder

class MultiOmicAutoencoder(nn.Module):
    """
    Standard bottleneck autoencoder with separate encoders per modality.
    Each modality is encoded independently, concatenated, and passed through
    a bottleneck layer. The decoder mirrors the process.
    """
    def __init__(self, idx, latent_dim=64):
        super().__init__()
        
        def make_encoder(input_dim, hidden=256, out=64):
            return nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, out),
                nn.ReLU()
            )

        # Separate encoder for each modality
        self.enc_clin = make_encoder(idx["clinical"][1] - idx["clinical"][0])
        self.enc_mut = make_encoder(idx["mutation"][1] - idx["mutation"][0])
        self.enc_exp = make_encoder(idx["expression"][1] - idx["expression"][0])
        self.enc_cna = make_encoder(idx["cna"][1] - idx["cna"][0])

        # Bottleneck after concatenation (4 * 64 = 256 -> latent_dim)
        in_concat = 64 * 4
        self.bottleneck = nn.Linear(in_concat, latent_dim)

        # Decoder
        total_features = sum((idx[k][1] - idx[k][0]) for k in idx)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, total_features)
        )

        self.idx = idx

    def encode(self, x):
        """Extract latent representation."""
        c_start, c_end = self.idx["clinical"]
        m_start, m_end = self.idx["mutation"]
        e_start, e_end = self.idx["expression"]
        n_start, n_end = self.idx["cna"]

        h_c = self.enc_clin(x[:, c_start:c_end])
        h_m = self.enc_mut(x[:, m_start:m_end])
        h_e = self.enc_exp(x[:, e_start:e_end])
        h_n = self.enc_cna(x[:, n_start:n_end])

        h = torch.cat([h_c, h_m, h_e, h_n], dim=1)
        z = self.bottleneck(h)
        return z

    def decode(self, z):
        """Reconstruct from latent representation."""
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z
    

class DenseBlock(nn.Module):
    """Dense layer with optional batch normalization and dropout."""
    def __init__(self, in_dim, out_dim, dropout=0.2, use_bn=True):
        super().__init__()
        layers = [nn.Linear(in_dim, out_dim), nn.ReLU()]
        if use_bn:
            layers.append(nn.BatchNorm1d(out_dim))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

# ---------------------------------------------------------------------------
### Variational Autoencoders
# ---------------------------------------------------------------------------
### 3.1 MultiOmicAutoencoder

class MultiOmicVAE(nn.Module):
    """
    Variational Autoencoder with separate encoders per modality.
    Each modality is encoded independently, then fused before sampling
    from a probabilistic latent space (mu, logvar).
    """
    def __init__(self, idx, latent_dim=64, dropout=0.2):
        super().__init__()
        self.idx = idx

        # Separate encoder for each modality
        def mk_encoder(input_dim):
            return nn.Sequential(
                DenseBlock(input_dim, 2048, dropout),
                DenseBlock(2048, 512, dropout),
                DenseBlock(512, 128, dropout),
            )

        self.enc_clin = mk_encoder(idx["clinical"][1] - idx["clinical"][0])
        self.enc_mut = mk_encoder(idx["mutation"][1] - idx["mutation"][0])
        self.enc_exp = mk_encoder(idx["expression"][1] - idx["expression"][0])
        self.enc_cna = mk_encoder(idx["cna"][1] - idx["cna"][0])

        # Fusion and latent space
        fusion_input = 128 * 4
        self.fusion_norm = nn.LayerNorm(fusion_input)
        self.fc_mu = nn.Linear(fusion_input, latent_dim)
        self.fc_logvar = nn.Linear(fusion_input, latent_dim)

        # Decoder
        total_features = sum((idx[k][1] - idx[k][0]) for k in idx)
        self.decoder = nn.Sequential(
            DenseBlock(latent_dim, 512, dropout),
            DenseBlock(512, 2048, dropout),
            nn.Linear(2048, total_features),
        )

    def slice_inputs(self, x):
        """Extract modality slices from concatenated feature vector."""
        slices = {}
        for key, (start, end) in self.idx.items():
            slices[key] = x[:, start:end]
        return slices

    def encode(self, x):
        """Encode to latent parameters (mu, logvar)."""
        sl = self.slice_inputs(x)
        h_c = self.enc_clin(sl["clinical"])
        h_m = self.enc_mut(sl["mutation"])
        h_e = self.enc_exp(sl["expression"])
        h_n = self.enc_cna(sl["cna"])

        h = torch.cat([h_c, h_m, h_e, h_n], dim=1)
        h = self.fusion_norm(h)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = mu + eps * std."""
        eps = torch.randn_like(mu)
        std = torch.exp(0.5 * logvar)
        return mu + eps * std

    def decode(self, z):
        """Decode from latent representation."""
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z


def vae_loss(recon, x, mu, logvar, beta=1.0, recon_type="mse"):
    """
    Compute VAE loss: reconstruction + beta * KL divergence.
    
    Args:
        recon: Reconstructed data
        x: Original data
        mu: Latent mean
        logvar: Latent log-variance
        beta: Weighting factor for KL term
        recon_type: 'mse' or 'mae' for reconstruction loss
    """
    # Reconstruction loss
    if recon_type == "mse":
        recon_loss = F.mse_loss(recon, x, reduction="mean")
    else:
        recon_loss = F.l1_loss(recon, x, reduction="mean")

    # KL divergence
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + beta * kl, recon_loss, kl

def train_vae(model, X, epochs=100, batch_size=32, lr=1e-3,
              beta_final=1.0, warmup_epochs=30):
    """
    Train VAE with KL warm-up schedule.
    
    Args:
        model: MultiOmicVAE instance
        X: Input data (n_samples, n_features)
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        beta_final: Final KL weighting factor
        warmup_epochs: Epochs to warm up KL term to beta_final
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)

    for ep in range(epochs):
        total, recon_l, kl_l = 0, 0, 0

        # KL warm-up schedule
        beta = min(beta_final, (ep + 1) / warmup_epochs * beta_final)

        for batch in loader:
            x = batch[0].to(device)
            recon, mu, logvar, _ = model(x)

            loss, rloss, kloss = vae_loss(recon, x, mu, logvar, beta)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item()
            recon_l += rloss.item()
            kl_l += kloss.item()

        scheduler.step(total)

        if (ep + 1) % 10 == 0:
            print(f"epoch {ep+1:3d}/{epochs} | loss={total:.4f} | recon={recon_l:.4f} | KL={kl_l:.4f} | beta={beta:.3f}")


# ---------------------------------------------------------------------------
### Variational Autoencoders 2
# ---------------------------------------------------------------------------
# MOVE-Style VAE

class MoveStyleVAE(nn.Module):
    """
    MOVE-style VAE with per-modality reconstruction weighting.
    Based on: Allesøe et al., Nat Biotechnol (2023).
    
    Features:
    - Separate encoders per modality
    - Per-block MSE loss weighting for balanced learning
    - KL annealing for stable training
    """
    def __init__(
        self,
        continuous_shapes,
        num_hidden=(2048, 1024, 512),
        num_latent=64,
        beta=0.01,
        dropout=0.2,
        device=None,
        continuous_weights=None,
    ):
        super().__init__()
        self.continuous_shapes = continuous_shapes
        self.num_continuous = int(np.sum(continuous_shapes))
        self.input_size = self.num_continuous
        self.num_hidden = list(num_hidden)
        self.num_latent = num_latent
        self.beta = beta
        self.dropout_p = dropout
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

        if continuous_weights is not None:
            assert len(continuous_weights) == len(continuous_shapes)
            self.continuous_weights = continuous_weights
        else:
            self.continuous_weights = [1.0] * len(continuous_shapes)

        # Activation and dropout
        self.act = nn.LeakyReLU()
        self.dropout = nn.Dropout(p=self.dropout_p)

        # Encoder
        self.encoder_layers = nn.ModuleList()
        self.encoder_batchnorms = nn.ModuleList()
        prev = self.input_size
        for h in self.num_hidden:
            self.encoder_layers.append(nn.Linear(prev, h))
            self.encoder_batchnorms.append(nn.BatchNorm1d(h))
            prev = h

        # Latent space
        self.mu = nn.Linear(self.num_hidden[-1], self.num_latent)
        self.logvar = nn.Linear(self.num_hidden[-1], self.num_latent)

        # Decoder
        self.decoder_layers = nn.ModuleList()
        self.decoder_batchnorms = nn.ModuleList()
        prev = self.num_latent
        for h in reversed(self.num_hidden):
            self.decoder_layers.append(nn.Linear(prev, h))
            self.decoder_batchnorms.append(nn.BatchNorm1d(h))
            prev = h

        self.out = nn.Linear(self.num_hidden[0], self.input_size)
        self.to(self.device)

    def encode(self, x):
        """Encode to latent parameters."""
        h = x
        for layer, bn in zip(self.encoder_layers, self.encoder_batchnorms):
            h = layer(h)
            h = self.act(h)
            h = self.dropout(h)
            h = bn(h)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """Decode from latent representation."""
        h = z
        for layer, bn in zip(self.decoder_layers, self.decoder_batchnorms):
            h = layer(h)
            h = self.act(h)
            h = self.dropout(h)
            h = bn(h)
        recon = self.out(h)
        return recon

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def loss_function(self, x, recon, mu, logvar, kld_w=1.0):
        """
        Per-block MSE loss + weighted KL divergence.
        """
        batch_size = x.shape[0]
        
        # Per-block MSE
        start = 0
        mse_terms = []
        for idx, block_size in enumerate(self.continuous_shapes):
            end = start + block_size
            x_block = x[:, start:end]
            recon_block = recon[:, start:end]
            mse_block = nn.functional.mse_loss(recon_block, x_block, reduction='sum') / batch_size / float(block_size)
            mse_terms.append(mse_block * float(self.continuous_weights[idx]))
            start = end

        MSE = torch.stack(mse_terms).sum()
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        KLD_weighted = self.beta * kld_w * KLD

        return MSE + KLD_weighted, MSE.item(), KLD.item()

    @torch.no_grad()
    def project(self, dataloader):
        """Extract latent means for all samples."""
        self.eval()
        mus = []
        for (batch,) in dataloader:
            x = batch.to(self.device)
            mu, _ = self.encode(x)
            mus.append(mu.detach().cpu())
        return torch.cat(mus, dim=0).numpy()


def train_move_style_vae(
    merged,
    continuous_shapes,
    num_hidden=(2048, 1024, 512),
    num_latent=64,
    beta=0.01,
    dropout=0.2,
    continuous_weights=None,
    lr=1e-3,
    batch_size=32,
    epochs=80,
    kl_warmup_epochs=15,
):
    """Train MOVE-style VAE with KL annealing."""
    X = torch.tensor(merged, dtype=torch.float32)
    ds = TensorDataset(X)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = MoveStyleVAE(
        continuous_shapes=continuous_shapes,
        num_hidden=num_hidden,
        num_latent=num_latent,
        beta=beta,
        dropout=dropout,
        continuous_weights=continuous_weights,
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_kld = 0.0

        # KL warmup
        kld_w = min(1.0, epoch / max(1.0, kl_warmup_epochs))

        for (batch,) in loader:
            batch = batch.to(model.device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, mse_val, kld_val = model.loss_function(batch, recon, mu, logvar, kld_w=kld_w)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_mse += mse_val
            epoch_kld += kld_val

        epoch_loss /= len(loader)
        epoch_mse /= len(loader)
        epoch_kld /= len(loader)
        scheduler.step(epoch_loss)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{epochs}  loss={epoch_loss:.6f}  mse={epoch_mse:.6f}  kld={epoch_kld:.6f}  kld_w={kld_w:.3f}")

    return model