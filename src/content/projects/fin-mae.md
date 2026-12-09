# Fin-MAE: Financial Masked Autoencoder for Time-Series Forecasting

```
  _____ _             __  __    _    _____ 
 |  ___(_)_ __       |  \/  |  / \  | ____|
 | |_  | | '_ \ _____| |\/| | / _ \ |  _|  
 |  _| | | | | |_____| |  | |/ ___ \| |___ 
 |_|   |_|_| |_|     |_|  |_/_/   \_\_____|
```

> **Self-supervised Vision Transformer (ViT) pre-trained with a Masked Autoencoder (MAE) objective on 2D Gramian Angular Fields and Wavelet Spectrograms of S&P 500 15-minute OHLCV time-series.**

---

## 🎯 Overview & Problem Statement

Traditional sequential financial models (LSTMs, GRUs) process 1D price arrays, making them vulnerable to sequential bias, short effective memory, and single-scale limitations when confronting noisy, non-stationary markets. Meanwhile, human traders visually recognize multi-scale structural chart patterns invariant across time horizons.

**Fin-MAE** adapts self-supervised computer vision to quantitative finance by transforming 1D financial time-series into multi-channel 2D images—stacking **Gramian Angular Fields (GAF)** and **Wavelet Transform Spectrograms**—and pre-training a **Vision Transformer (ViT)** with a **Masked Autoencoder (MAE)** objective to learn market "visual grammar" without relying on scarce, noisy price labels.

---

## 🏗️ System Architecture & Data Flow

```
+-----------------------------------------------------------------------+
| S&P 500 Data Pipeline (10+ Years, 15-min OHLCV Bars)                  |
|  - Split/dividend adjustment & missing-bar forward-fill/interpolation |
|  - Rolling 2-day windows (~52 bars of 15-min data)                    |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
| 1D-to-2D Multi-Channel Image Transformation                           |
|  - Channel 1: Gramian Angular Fields (polar temporal correlations)    |
|  - Channel 2: Wavelet Transform Spectrograms (time-frequency spikes)  |
+-----------------------------------+-----------------------------------+
                                    |
        +---------------------------+---------------------------+
        | Stage 1: Self-Supervised Pre-Training                 |
        v                                                       |
+--------------------------------------------------+            |
| ViT Masked Autoencoder (75% Random Patch Masking)|            |
|  - ViT Encoder embeds visible 16x16 patches      |            |
|  - Lightweight Decoder reconstructs masked pixels|            |
|  - Objective: Pixel-wise MSE on masked patches   |            |
+-----------------------+--------------------------+            |
                        |                                       |
                        v (Discard Decoder, Attach MLP Head)    |
+---------------------------------------------------------------+-------+
| Stage 2: Supervised Fine-Tuning & Walk-Forward Evaluation             |
|  - 4-hr Directional Forecasting ("Up >1%", "Down >1%", "Neutral")     |
|  - Volatility Regime Prediction & Dense Instrument Embeddings         |
|  - Benchmarked vs. LSTM, GRU, PatchTST, and Non-Pretrained ResNet-50  |
+-----------------------------------------------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **2D Market Geometry Encoding**: Converts 1D OHLCV rolling windows into stacked **Gramian Angular Fields (GAF)** (preserving polar temporal correlations) and **Wavelet Spectrograms** (capturing localized volatility spikes vs. slow trends).
- **Self-Supervised MAE Pre-Training**: Masks **75%** of non-overlapping 16×16 patches so the ViT encoder + lightweight decoder must reconstruct missing market states via pixel-wise MSE, forcing structural representation learning without labels.
- **S&P 500 Multi-Cycle Data Pipeline**: Processes **10+ years** of 15-minute OHLCV bars across all S&P 500 components with split/dividend adjustment and rolling window generation.
- **Leakage-Free Walk-Forward Benchmarking**: Evaluates downstream 4-hour directional forecasting and volatility regime classification via strict walk-forward time-series cross-validation against **LSTM**, **GRU**, **PatchTST**, and non-pretrained **ResNet-50** ablations using Accuracy, F1, and MCC.

---

## 📊 Research & Evaluation Design

| Dimension | Specification | Purpose |
| :--- | :--- | :--- |
| **Data Universe & Horizon** | **All S&P 500 Components (10+ Years)** | Captures diverse bull, bear, and volatility regimes |
| **Sampling Granularity** | **15-Minute OHLCV Bars (~52-bar windows)** | Multi-scale intra-day + multi-day structure |
| **Pre-Training Objective** | **75% Patch Masking / Pixel MSE** | Self-supervised market representation learning |
| **Downstream Tasks** | **4-Hr Direction (3-Class) & Volatility** | Directional prediction, regime shifts, embeddings |
| **Baselines & Metrics** | **LSTM, GRU, PatchTST, ResNet-50** | Walk-forward CV scored by Accuracy, F1, MCC |

---

## 🛠️ Tech Stack & Badges

- **Deep Learning**: `PyTorch`, `Vision Transformer (ViT)`, `Masked Autoencoder (MAE)`, `Self-Supervised Learning`
- **Signal Processing**: `Gramian Angular Fields (GAF)`, `Wavelet Transform Spectrograms`
- **Data & Evaluation**: `yfinance`, `Walk-Forward Cross-Validation`, `MCC / F1 / Accuracy`, `Ablation Studies`

---

## 🔗 Project Status

- **Scope**: Local Quantitative Deep Learning Research Project (`FinMAE/`)
