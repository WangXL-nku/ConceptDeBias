# ConceptDeBias

**Interpretable Bias Mitigation via Concept Decomposition in Deep Neural Networks**

[![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-1E3A5F)](https://2026.ieeeicassp.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-D9534F)](#)
[![License](https://img.shields.io/badge/License-MIT-2E8B8B)](LICENSE)

> **TL;DR** — We propose a **label-free** way to identify and quantify bias in deep models by decomposing their latent representations into human-interpretable concepts. Our **Bias Coefficient** plugs into existing fairness pipelines and achieves new SOTA on 3 benchmarks × 3 fairness metrics — *without using a single sensitive attribute label*.

---

## 📖 Overview

<p align="center">
  <img src="docs/framework.png" width="90%" alt="Framework Overview"/>
</p>

ConceptDeBias addresses two long-standing limitations in fairness research:

1. **Most fairness methods require sensitive attribute annotations**, which are often unavailable, costly, or ethically sensitive to collect.
2. **Bias Label-Unaware (BL-U) methods** rely on auxiliary bias models that may not align with what the main model actually learns.

We provide an **interpretable, annotation-free** alternative by:

- 🔍 **Decomposing** the model's latent space into semantically meaningful concepts via NMF.
- 🖼️ **Visualizing** each concept through Concept Activation Maps that reveal what the model has learned.
- 🤖 **Auditing** these concepts with a multi-modal LLM (Qwen2.5-VL) to flag biased ones — no human labeling required.
- 📊 **Quantifying** per-sample bias influence through a novel **Bias Coefficient** *bᵢ*.
- 🎯 **Optimizing** fairness through a two-stage label-flipping framework that targets biased samples.

---

## ✨ Key Results

| Dataset | Metric | Best Baseline | **Ours (λ=0.5)** | Improvement |
|---|---|---|---|---|
| CelebA (Blonde Hair) | ΔSPD ↑ | 0.024 (FAAP/FLAC) | **0.033** | **+37.5%** |
| CelebA (Blonde Hair) | ΔEOD ↑ | 0.048 (FLAC) | **0.052** | **+8.3%** |
| UTKFace (Gender) | ΔSPD ↑ | 0.052 (FLAC) | **0.054** | **+3.8%** |
| UTKFace (Gender) | ΔEOD ↑ | 0.035 (BC) | **0.037** | **+5.7%** |
| LFW (Attractive) | ΔSPD ↑ | 0.035 (FLAC) | **0.041** | **+17.1%** |
| LFW (Attractive) | ΔEOD ↑ | 0.037 (FLAC) | **0.047** | **+27.0%** |

See the [paper](#) for full results including ΔDEO and ablations on the bias-fairness trade-off parameter λ.

---

## 🚀 Quick Start

> **Note**: Full training code will be released after the conference. The snippets below illustrate the core algorithmic contributions and are ready for integration into your own pipelines.

### Installation

```bash
git clone https://github.com/<your-username>/ConceptDeBias.git
cd ConceptDeBias
pip install -r requirements.txt
```

### Compute Bias Coefficient (core algorithm)

```python
from conceptdebias import compute_bias_coefficients

# 1) Extract concepts from a trained model on a reference set
concepts, basis = nmf_decompose(model, dataloader, K=30)

# 2) Generate visual summaries and audit with an LLM
biased_concept_ids = llm_audit(concepts, model_name="Qwen2.5-VL-32B-Instruct")

# 3) Compute per-sample Bias Coefficients
bias_coeffs = compute_bias_coefficients(
    model, dataloader, basis, biased_concept_ids
)
# bias_coeffs[i] -> scalar; higher = more reliance on biased semantics
```

### Use Bias Coefficient in your fairness pipeline

```python
# Plug into any existing BL-A method by replacing uncertainty-based scores
composite_score = (1 - lam) * uncertainty_scores + lam * bias_coeffs
# Use composite_score in your label-flipping / re-weighting routine
```

---

## 📁 Repository Structure

```
ConceptDeBias/
├── conceptdebias/
│   ├── nmf_decomposition.py     # Concept extraction via NMF
│   ├── visual_explanation.py    # Concept activation map generation
│   ├── llm_auditor.py           # Multi-modal LLM bias auditing
│   ├── bias_coefficient.py      # Per-sample bias scoring
│   └── fairness_optimizer.py    # Two-stage optimization framework
├── prompts/
│   └── llm_audit_template.txt   # Structured prompt for the auditor
├── configs/
│   ├── celeba.yaml
│   ├── utkface.yaml
│   └── lfw.yaml
├── docs/
│   └── framework.png
└── README.md
```

---

## 🔬 Method at a Glance

### Step 1 · Concept Decomposition

Given latent features **H** ∈ ℝ^(N×d), apply Non-negative Matrix Factorization:

```
min ‖H − WΨ‖²_F   subject to W, Ψ ≥ 0
```

where **Ψ** ∈ ℝ^(K×d) is the concept dictionary (K=30) and **W** ∈ ℝ^(N×K) is the sample-concept association matrix.

### Step 2 · Concept Visual Explanation Maps

For each spatial location *q* with feature **h**_q, solve NNLS to get concept activations, then aggregate over tiles. Stitch top-n tiles per concept into a visual summary map.

### Step 3 · LLM Auditing

A structured prompt asks the LLM to evaluate each concept's visual summary for stereotypical associations with protected attributes (gender, race, age). Concepts flagged form the **biased concept set 𝓑**.

### Step 4 · Bias Coefficient

For sample *i*:

```
bᵢ = Σ_{k ∈ 𝓑} β̂ᵢ[k]
```

where β̂ᵢ[k] is the z-score-normalized activation of concept *k* on sample *i*.

### Step 5 · Two-Stage Fairness Optimization

Composite score:

```
S̃ᵢ = (1 − λ) · z̃ᵢ + λ · bᵢ
```

balancing model uncertainty *z̃ᵢ* (à la FLiPT) and bias influence *bᵢ*. Alternate between (a) SGD model updates and (b) projection of label flips under group fairness constraints.

---

## 📊 Datasets

| Dataset | Target | Sensitive Attribute | Source |
|---|---|---|---|
| CelebA | Blonde Hair | Gender | [link](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| UTKFace | Gender | Race | [link](https://susanqq.github.io/UTKFace/) |
| LFW | Attractive | Gender | [link](http://vis-www.cs.umass.edu/lfw/) |

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2026conceptdebias,
  title     = {ConceptDeBias: Interpretable Bias Mitigation via Concept Decomposition in Deep Neural Networks},
  author    = {Wang, Zhiyu and Xu, Sihan and Cai, Xiangrui},
  booktitle = {Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026}
}
```

---

## 🙏 Acknowledgements

This work is supported by the National Natural Science Foundation of China (No. 62572260), the National Natural Science Foundation of Tianjin, China (No. 25JCQNJC01380), and the Fundamental Research Funds for the Central Universities, Nankai University (No. 63251116).

We thank the anonymous ICASSP 2026 reviewers for their valuable feedback.

---

## 📬 Contact

- **Sihan Xu** (corresponding) — `xusihan@nankai.edu.cn`
- **Zhiyu Wang** — College of Cyber Science, Nankai University

For questions about reproduction, please open an issue.
