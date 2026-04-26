"""
ConceptDeBias: Bias Coefficient Computation
============================================

This module implements the core algorithmic contribution of the paper:
the Bias Coefficient b_i, a sample-level metric that quantifies the
influence of biased semantic concepts on a model's prediction —
without requiring sensitive attribute annotations.

Reference:
    Wang, Xu, Cai. "ConceptDeBias: Interpretable Bias Mitigation via
    Concept Decomposition in Deep Neural Networks." ICASSP 2026.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import nnls
from sklearn.decomposition import NMF
from torch.utils.data import DataLoader


# -----------------------------------------------------------------------
# Step 1 — Concept decomposition via Non-negative Matrix Factorization
# -----------------------------------------------------------------------

def nmf_decompose(
    model: nn.Module,
    dataloader: DataLoader,
    K: int = 30,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose model latent representations into K interpretable concepts.

    Args:
        model: Trained model with a feature extractor `f(.)`.
        dataloader: Dataloader providing reference images.
        K: Number of concepts (K=30 follows Fel et al., CVPR 2023).
        device: Compute device.

    Returns:
        W: (N, K) sample-concept association matrix.
        Psi: (K, d) concept dictionary (shared semantic vocabulary).
    """
    model.eval()
    feats = []
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            # Features after global average pooling, shape (B, d)
            h = model.extract_features(x)
            feats.append(h.cpu().numpy())
    H = np.concatenate(feats, axis=0)         # (N, d)
    H = np.maximum(H, 0)                      # NMF requires non-negativity

    nmf = NMF(n_components=K, init="nndsvda", max_iter=500, random_state=0)
    W = nmf.fit_transform(H)                  # (N, K)
    Psi = nmf.components_                     # (K, d)
    return W, Psi


# -----------------------------------------------------------------------
# Step 2 — Visual concept activation map (NNLS at each spatial location)
# -----------------------------------------------------------------------

def concept_activation_map(
    feature_map: np.ndarray,    # (h, w, d), output of conv layer before GAP
    Psi: np.ndarray,            # (K, d) fixed concept dictionary
) -> np.ndarray:
    """Compute per-location concept activations via NNLS.

    Returns:
        activations: (h, w, K) concept activation map.
    """
    h, w, d = feature_map.shape
    K = Psi.shape[0]
    flat = feature_map.reshape(-1, d)       # (h*w, d)
    out = np.zeros((flat.shape[0], K))
    for q in range(flat.shape[0]):
        # arg min_{beta >= 0} || flat[q] - beta @ Psi ||_2^2
        beta, _ = nnls(Psi.T, flat[q])
        out[q] = beta
    return out.reshape(h, w, K)


def tile_pool(
    activations: np.ndarray,    # (h, w, K)
    tile_size: int = 4,
) -> np.ndarray:
    """Average-pool the activation map into non-overlapping tiles.

    Returns:
        tile_activations: (T, K), one row per tile.
    """
    h, w, K = activations.shape
    th, tw = h // tile_size, w // tile_size
    tiles = np.zeros((th * tw, K))
    idx = 0
    for i in range(th):
        for j in range(tw):
            patch = activations[
                i * tile_size : (i + 1) * tile_size,
                j * tile_size : (j + 1) * tile_size,
                :,
            ]
            tiles[idx] = patch.mean(axis=(0, 1))
            idx += 1
    return tiles


# -----------------------------------------------------------------------
# Step 4 — Bias Coefficient (Steps 1-3 produce inputs to this function)
# -----------------------------------------------------------------------

def compute_bias_coefficients(
    sample_concept_activations: np.ndarray,   # (N, K) per-sample activations
    biased_concept_ids: list[int],            # output of llm_audit
) -> np.ndarray:
    """Compute the Bias Coefficient b_i for each sample.

    b_i = sum_{k in B} z_score(activation[i, k])

    where B is the set of biased concept indices flagged by the LLM auditor.

    Args:
        sample_concept_activations: (N, K) per-sample concept activation
            scores. Typically the W matrix from nmf_decompose, or aggregated
            per-sample activations from concept_activation_map.
        biased_concept_ids: Indices of concepts identified as biased by the
            LLM auditor.

    Returns:
        bias_coeffs: (N,) array of per-sample bias coefficients. Higher
            values indicate greater reliance on biased semantics.
    """
    if not biased_concept_ids:
        # No biased concepts identified — coefficient is 0 for all samples.
        return np.zeros(sample_concept_activations.shape[0])

    # z-score normalization per concept (across samples)
    mu = sample_concept_activations.mean(axis=0, keepdims=True)
    sigma = sample_concept_activations.std(axis=0, keepdims=True) + 1e-8
    normed = (sample_concept_activations - mu) / sigma

    # Sum activations on biased concepts only
    bias_coeffs = normed[:, biased_concept_ids].sum(axis=1)
    return bias_coeffs


# -----------------------------------------------------------------------
# Step 5 — Composite score for two-stage fairness optimization
# -----------------------------------------------------------------------

def composite_fairness_score(
    uncertainty_scores: np.ndarray,   # z_tilde from FLiPT or any uncertainty estimator
    bias_coeffs: np.ndarray,          # output of compute_bias_coefficients
    lam: float = 0.5,
) -> np.ndarray:
    """Combine model uncertainty and bias influence for label-flip ranking.

        S_tilde_i = (1 - lambda) * z_tilde_i + lambda * b_i

    A higher S_tilde indicates a sample that is BOTH uncertain AND biased —
    the most informative target for label flipping in the fairness
    optimization stage.

    Args:
        uncertainty_scores: (N,) per-sample uncertainty scores.
        bias_coeffs: (N,) per-sample Bias Coefficients.
        lam: Trade-off between uncertainty (lam=0) and bias (lam=1).
             Paper recommends lam in {0.1, 0.3, 0.5}.

    Returns:
        composite: (N,) composite scores for downstream label-flip projection.
    """
    # Normalize both signals to comparable scales before combining.
    def _zscore(x):
        return (x - x.mean()) / (x.std() + 1e-8)

    z = _zscore(uncertainty_scores)
    b = _zscore(bias_coeffs)
    return (1.0 - lam) * z + lam * b


# -----------------------------------------------------------------------
# Convenience: end-to-end pipeline
# -----------------------------------------------------------------------

def run_bias_assessment(
    model: nn.Module,
    dataloader: DataLoader,
    llm_auditor_fn,         # callable: (visual_maps) -> list[int] of biased ids
    K: int = 30,
    device: str = "cuda",
) -> np.ndarray:
    """End-to-end Bias Coefficient computation for a labeled dataset.

    Returns:
        bias_coeffs: (N,) per-sample Bias Coefficients.
    """
    W, Psi = nmf_decompose(model, dataloader, K=K, device=device)
    # `llm_auditor_fn` is responsible for generating visual summaries from
    # the (W, Psi) pair and prompting the multi-modal LLM. See llm_auditor.py.
    biased_ids = llm_auditor_fn(W, Psi, dataloader)
    return compute_bias_coefficients(W, biased_ids)
