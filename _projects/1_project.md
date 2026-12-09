---
layout: page
title: Improved InfLoRA with Dynamic Subspace Pruning & Spatial Foveation
description: Resolving subspace choking, domain shortcuts, and deep-layer collapse in ViT continual learning
img: assets/img/project1.png
importance: 1
category: work
---

### Overview
This project extends **InfLoRA** (*"Interference-Free Low-Rank Adaptation for Continual Learning"*, [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Liang_InfLoRA_Interference-Free_Low-Rank_Adaptation_for_Continual_Learning_CVPR_2024_paper.html)) on **ViT-B/16**[cite: 3]. While baseline InfLoRA enforces stability via null-space orthogonal projection, long continual learning sequences suffer from three failure modes: **late-stage plasticity saturation (subspace choking)**, **vulnerability to non-causal domain shortcuts**, and **representation collapse in deep Vision Transformer blocks**[cite: 3].

<div class="row justify-content-sm-center">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/project1.png" title="Improved InfLoRA Architecture" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    Overview of windowed subspace pruning, multi-view shortcut purging, and higher-layer 2D spatial foveation on ViT-B/16.
</div>

---

### Core Algorithmic & Architectural Contributions

1. **Windowed Prototype Subspace Pruning with Tenured Immunity:**
   * **Problem:** Locking every past task's subspace directions (`I - Q Qᵀ → 0`) chokes the null space over 20 sessions on ImageNet-R (new-class accuracy drops to **69.15%**), whereas naive global pruning causes compounding age decay (`(0.92)¹⁹ ≈ 20%` surviving energy) and crashes Task 0 retention by **-14.75%**.
   * **Solution:** Moving-window pruning (`W = 3`, capping decay at `(0.92)³ ≈ 77.8%`) paired with permanent **Tenured Immunity** on Task 0 preserves foundational retention (**72.95% / 75.14%**) while unlocking a **+6.78% plasticity surge on Task 19 (75.93%)**[cite: 3].

2. **Cross-Domain Multi-View Shortcut Purging (`InfLoRA_Domain_Filter`):**
   * **Problem:** Sequential domain shifts across **DomainNet** (Clipart, Painting, Sketch, Quickdraw, Real; 345 classes) introduce photometric tints and style artifacts that pollute adaptation subspaces.
   * **Solution:** A cross-class prototype variance filter purges **25%–40% of uninformative tail dimensions** across intermediate layers (freeing **313 / 1,358** candidate dimensions)—pruning conservatively (~25%) in earlier structural blocks (Layers 3–7) and aggressively (~40%) in deeper stylistic blocks (Layers 8–11).
   * **Impact:** Matches baseline accuracy (**73.91% vs. 73.80%**) and improves Task 0 retention (**73.97% vs. 73.10%**) while lowering Expected Calibration Error (**ECE: 3.80% → 3.59%**)[cite: 3].

3. **Higher-Layer 2D Spatial Foveation Bottleneck:**
   * **Problem:** Self-attention in deep ViT blocks (Layers 8–12) absorbs low-level pixel jitter, while uniform token dropout destroys central object semantics.
   * **Solution:** A single-entry bottleneck at **Layer 8** maintains a 100% immune foveal core (`r ≤ 3.5`, 32 patches) and applies expectation-preserving peripheral masking (`r > 3.5`, `p_max = 0.20`, `x̃ = x · m / (1 - p(r))`), paired with deep prototype constraint pruning in Layers 8–12[cite: 3].

---

### Experimental Benchmarks

#### 1. Stability vs. Plasticity on ImageNet-R (20 Tasks, 200 Classes)

| Method / Configuration | Task 0 (Oldest) | Task 19 (Newest) | Cum. Avg (ACC₂₀) | Final CIL (200 Cls) | ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline InfLoRA (CVPR'24)** | **77.32%** | 69.15% | **76.88%** | **70.07%** | 1.87% |
| **Unwindowed Global Pruning** | 62.57% (-14.8%) | 88.14% (+19.0%) | 73.71% | 60.98% | 1.88% |
| **Windowed W = 5 (Ours)** | 73.12% | 73.56% (+4.4%) | 75.87% | 67.08% | 1.71% |
| **Windowed W = 3 (Ours)** | 72.95% | **75.93% (+6.8%)** | 75.62% | 66.98% | **1.37%** |
| **Foveated + Deep Prune (Best)** | 75.14% | **75.93% (+6.8%)** | 75.97% | 67.62% | 1.70% |

#### 2. Capacity & Calibration Gains (Foveated + Deep Prune vs. Baseline)
* **Subspace Capacity Freed:** Releases **254 dimensions (9.4% total network capacity)**—147 dims in Layers 1–6 and 107 dims in Layers 7–12.
* **Classification Block Plasticity:** Expands Layer 12 update capacity by **+63.3%** (from 90 to **147 allowed update dimensions**).
* **Efficiency Trade-Off:** Delivers a **+6.78% accuracy gain on new classes** and lower ECE (**1.70% vs. 1.87%**) while keeping cumulative lifelong accuracy within **0.91%** of baseline (**75.97% vs. 76.88%**)[cite: 3].

---

### Modular Codebase Highlights
* `methods/prototype_pruner.py` — Dual-directional prototype variance pruner with moving-window tenure and permanent immunity.
* `methods/inflora_filter.py` — Subspace constraint release and single-entry foveated bottleneck trainer.
* `methods/inflora_domain_filter.py` — Multi-view shortcut purger and cross-domain variance filter.
* `models/sinet_inflora.py` — Biologically-inspired 2D spatial foveated token masking module for Vision Transformers[cite: 3].
