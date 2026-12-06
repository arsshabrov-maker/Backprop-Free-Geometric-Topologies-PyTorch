# 🔬 Geometric Gradient-Cut Topologies & Dynamic Neural Architectures in PyTorch

**Author:** Arsenii Shabrov  
**Framework:** PyTorch, Scikit-Learn, NumPy  
**Related Project:** [Tensor Forge: Visual AI Architecture Sandbox & PyTorch Game](https://github.com/arsshabrov-maker/Tensor-Forge-AI-Architecture-Game)

---

## 📌 Overview & Research Motivation

This repository documents a systematic series of controlled PyTorch experiments exploring non-standard neural network topologies, local learning rules without end-to-end backpropagation, and dynamic routing mechanisms—benchmarked against **parameter-matched Standard MLP and Mixture-of-Experts (MoE)** baselines across multiple random seeds.

Every experiment prioritizes **empirical honesty**: both strong positive results and negative ablation findings are reported transparently.

---

## 🧪 Study 1: 2D Geometric Gradient-Cut Topologies (Backpropagation-Free)

Instead of cutting gradients only between flat horizontal layers (`=` as in Hinton's *Forward-Forward*), we partitioned neural networks into isolated 2D geometric zones (`tensor.detach()` across cut boundaries), where each block optimizes a local class-separation goodness objective on the **Non-Linear Double Spiral** (5 random seeds: `42, 100, 777, 2024, 9999`).

| Rank | Backpropagation-Free Topology | Spatial Cut Geometry | Test Accuracy (5 Seeds) |
| :--- | :--- | :--- | :---: |
| **1** | **Concentric Rings: Outside-In (`24 → 16 → 8 → 1`)** | Radial compression funnel from wide outer perimeter to central core node | **`99.20% ± 0.75%`** |
| **2** | **Concentric Rings: Center-Out (`1 → 8 → 16 → 24`)** | Radial expansion wave from central observer node outward | **`98.10% ± 1.28%`** |
| **3** | **4-Ray Diagonal `X`-Cross (Corners to Center)** | Left encoder funnel + 2 lateral wing resonators + right decoder | **`97.70% ± 0.40%`** |
| **4** | **Bottom-Right Gnomon Cascade (`11 → 9 → 7 → 5 → 3 → 1`)** | Nested L-shaped odd shells shrinking toward corner node | **`97.70% ± 2.09%`** |
| **5** | **Pinwheel `C4` Swirl (`12 × 4` G-blocks + `1` Core)** | 12 isolated 4-neuron L-blocks rotating around 1 central core (`49` units) | **`97.00% ± 0.95%`** |
| **6** | **3-Ray `T`-Cut & Inverted `⊥`-Cut** | Continuous horizontal corridor + 2 isolated lateral quadrants | **`96.80% ± 2.16%`** |
| **7** | **Bottom-Left Gnomon Cascade (`1 → 3 → 5 → 7 → 9 → 11`)** | Nested L-shaped odd shells expanding from single corner neuron | **`96.60% ± 2.33%`** |
| **8** | **Single Diagonal Cut (`\`)** | 2 triangular sectors (compressing lower + expanding upper) | **`96.50% ± 2.17%`** |
| **9** | **3-Ray `Y`-Fork & Inverted `Λ`-Fork** | Central junction splitting into 2 symmetric branches | **`95.20% ± 2.68%`** |
| **10** | **Classic Forward-Forward (`=` Flat Layers)** | Standard layer-wise horizontal gradient cut (Baseline) | **`95.00% ± 1.58%`** |
| **11** | **Fine-Grained `2×2` Cell Grid (`12 × 4` units)** | Over-fragmented 4-neuron square patches | **`86.60% ± 1.93%`** |
| *Ref* | *End-to-End Standard MLP (Full Backprop)* | *Global gradient flow across all layers (Upper-Bound Reference)* | *`99.60% ± 0.58%`* |

### Key Takeaways (Study 1)
* **Radial Funnel Law:** Converging concentric shells (`24 → 16 → 8 → 1`) reach **`99.20% ± 0.75%`** without global backpropagation—beating flat Forward-Forward (`95.00%`) by **`+4.20%`**.
* **Rotational `C4` vs. Cartesian Grids:** Under a strict 4-neuron block limit, rotating L-shaped (`Г`) pinwheel blocks (`97.00%`) outperform `2×2` square cells (`86.60%`) by **`+10.40%`**.

---

## 🧪 Study 2: Multi-Pass Inner Dialogue & Dynamic Edge Routing (10-Dataset × 5-Seed Benchmark)

We evaluated 6 dynamic dialogue and routing architectures against parameter-matched **Standard MLP** and **Standard MoE** baselines across **10 diverse tasks** (`400` total runs across 5 random seeds), including chaotic time-series forecasting (`+5 steps`), out-of-distribution scale shift (`×2.5`), `30%` sensor dropout, and continual learning.

| Architecture | Overall Mean (10 Datasets) | Digits `8×8` (5 Seeds) | Future Chaos (`+5 Steps`) | OOD Scale Shift (`×2.5`) |
| :--- | :---: | :---: | :---: | :---: |
| **Dial + Interval-1/10 Edges** | **`83.97%`** | `96.31%` | `57.01%` | `89.60%` |
| **Standard MLP (Baseline)** | `83.41%` | `96.89%` | `56.92%` | `92.60%` |
| **Dialogue: Ring Whisper (`1←2←3←1`)** | `83.11%` | `96.67%` | `57.19%` | **`93.20%`** |
| **Dialogue: Mean Broadcast** | `82.89%` | **`97.16%`** | `57.19%` | `92.80%` |
| **Dial + Low-Rank Determiner** | `82.16%` | `96.62%` | `57.19%` | `91.10%` |
| **Standard MoE (Baseline)** | `81.78%` | `96.84%` | `55.20%` | `91.50%` |
| **Contrastive + 44-Atlas MoE** | `81.06%` | `96.18%` | `56.65%` | `85.80%` |
| **Two-Step Act `[-1..0\|0..1]` + Ring** | `77.58%` | `96.18%` | **`60.90%`** | `81.70%` |

### Honest Ablation Note
An isolated 5-seed ablation on unscaled binary `10-bit Parity XOR` revealed that an initial `76.80%` spike in the multi-dataset run was driven by feature standardization (`StandardScaler`) and initialization variance rather than the interval gates alone (`53.60%–56.40%` on raw binary inputs). Including this control check prevents false positives.

---

## 🚀 Quick Start

```bash
git clone https://github.com
cd Backprop-Free-Geometric-Topologies-PyTorch
pip install torch scikit-learn numpy
python geometric_cuts_benchmark.py
```
