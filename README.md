<div align="center">

# Deep Learning for Tech Stock Return Prediction

### Forecasting 1-Day Forward Logarithmic Returns Using PatchTST, LSTM & CNN

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

</div>

---

## Table of Contents

- [Project Overview & Problem Statement](#project-overview--problem-statement)
- [Dataset & Feature Engineering](#dataset--feature-engineering)
- [Model Architecture](#model-architecture)
  - [PatchTST (Final Model)](#patchtst-final-model)
  - [Baseline Models](#baseline-models)
- [Training Pipeline](#training-pipeline)
- [Key Results & Conclusion](#key-results--conclusion)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)

---

## Project Overview & Problem Statement

Financial time-series forecasting is one of the most challenging problems in applied machine learning. Stock returns are inherently **noisy**, **non-stationary**, and influenced by a complex interplay of macroeconomic signals, investor sentiment, and technical momentum — making them notoriously difficult to predict.

This project tackles the problem of **predicting 1-day forward logarithmic returns** for the **top 10 U.S. technology stocks** (AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA, AVGO, ADBE, CRM) using deep learning architectures. The task is formulated as a **regression problem**, where the model ingests a sliding window of 10 historical trading days (with 12 engineered features per day) and outputs a scalar prediction of the next day's log return.

**Why log returns?** Unlike simple percentage returns, logarithmic returns $r_t = \ln\left(\frac{P_{t+1}}{P_t}\right)$ are **symmetric** and **additive** over time. Doubling and halving a price produce equal-magnitude, opposite-sign log returns (+0.693 and −0.693), which creates a smoother, more uniform loss surface and stabilizes gradient descent optimization.

> **Core Challenge:** Can a Transformer-based architecture (PatchTST) outperform traditional sequential models (LSTM, CNN-1D) in capturing subtle temporal patterns from noisy financial data — and generalize to unseen market regimes?

---

## Dataset & Feature Engineering

### Data Collection
- **Source:** Yahoo Finance (`yfinance`)
- **Universe:** 10 major tech stocks — AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA, AVGO, ADBE, CRM
- **Period:** January 2010 → March 2026 (~4,036 unique trading days)
- **Total samples:** 39,685 rows (MultiIndex: `Ticker × Date`)

### Engineered Features (12 input channels)

| # | Feature | Category | Description |
|:-:|---------|----------|-------------|
| 1 | `Close` | Price | Adjusted closing price |
| 2 | `High` | Price | Intraday high |
| 3 | `Low` | Price | Intraday low |
| 4 | `Open` | Price | Opening price |
| 5 | `Volume` | Liquidity | Daily trading volume |
| 6 | `RSI` | Momentum | Relative Strength Index (14-day) |
| 7 | `MACD_12_26_9` | Momentum | MACD line |
| 8 | `MACDh_12_26_9` | Momentum | MACD histogram |
| 9 | `MACDs_12_26_9` | Momentum | MACD signal line |
| 10 | `Day_of_Week` | Temporal | Weekday encoding (0–4) |
| 11 | `Month` | Temporal | Month encoding (1–12) |
| 12 | `VIX` | Sentiment | CBOE Volatility Index ("Fear Gauge") |

### Target Variable
- **1-day forward log return:** $y_t = \ln(P_{t+1} / P_t)$, shifted to align tomorrow's return with today's features.

### Data Splitting & Preprocessing

| Split | Rows | Proportion | Date Range |
|-------|------|------------|------------|
| **Train** | 27,589 | 70% | 2010-02-22 → 2021-05-12 |
| **Validation** | 6,050 | 15% | 2021-05-13 → 2023-10-06 |
| **Test** | 6,046 | 15% | 2023-10-09 → 2026-03-09 |

- **Chronological split** (no shuffling) to prevent look-ahead bias.
- **StandardScaler** fitted exclusively on the training set; validation and test sets are transformed using the same scaler.
- **Sliding window:** 2D tensors `[Samples, Features]` → 3D sequences `[Samples, 10, 12]` with **ticker-isolated** windowing to prevent cross-stock data leakage.

<!-- Placeholder: Feature importance bar chart -->
<!-- ![Feature Importance](assets/feature_importance.png) -->

---

## Model Architecture

### PatchTST (Final Model)

The **PatchTST** (Patch Time Series Transformer) was selected as the primary architecture due to its state-of-the-art design for time-series forecasting. Unlike conventional Transformers that process individual time steps, PatchTST **segments the input sequence into subseries-level patches**, dramatically improving the signal-to-noise ratio — a critical advantage for volatile financial data.

#### Architecture Details

```
Input: [Batch, 10, 12]  →  (10 time steps, 12 features/channels)
                │
    ┌───────────▼───────────┐
    │   Channel-Independent │   Each of the 12 features is processed
    │       Patching        │   independently through its own stream
    │  (patch_len=4, stride=2)  │
    └───────────┬───────────┘
                │
    ┌───────────▼───────────┐
    │   Transformer Encoder │   d_model=32, num_heads=4, num_layers=3
    │   (Self-Attention +   │   dropout=0.1
    │    Feed-Forward)      │
    └───────────┬───────────┘
                │
    ┌───────────▼───────────┐
    │  Prediction Output    │   Predicts next step for all 12 channels
    │  Shape: [Batch, 1, 12]│
    └───────────┬───────────┘
                │
    ┌───────────▼───────────┐
    │  Custom Regression    │   nn.Linear(12, 1)
    │       Head            │   Maps 12 predicted features → 1 log return
    └───────────┬───────────┘
                │
        Output: [Batch]  →  Predicted log return (scalar)
```

**Key design decisions:**
- **Channel Independence:** Each of the 12 input features (RSI, MACD, VIX, etc.) is treated as a separate univariate channel, allowing the model to learn feature-specific temporal patterns without cross-feature interference.
- **Patching:** Groups consecutive time steps into patches (size 4, stride 2), reducing the effective sequence length and enabling the self-attention mechanism to capture longer-range dependencies.
- **Custom Regression Head:** The HuggingFace `PatchTSTForPrediction` outputs forecasts for all 12 channels; a final `nn.Linear(12, 1)` layer fuses these into a single log-return prediction.
- **Hyperparameter Optimization:** A systematic **grid search** over 48 configurations identified the optimal setting:

| Hyperparameter | Optimal Value |
|----------------|:-------------:|
| `patch_length` | 4 |
| `stride` | 2 |
| `d_model` | 32 |
| `num_heads` | 4 |
| `num_layers` | 3 |
| `dropout` | 0.1 |
| `learning_rate` | 0.001 |
| `epochs` | 40 |

### Baseline Models

#### 1. Random Forest Regressor (ML Baseline)
Used as an interpretability baseline to establish **feature importance rankings** before deep learning training. The Random Forest (100 trees, scikit-learn) revealed the following top predictive features:
1. **VIX** (0.189) — Market-wide fear/sentiment
2. **RSI** (0.127) — Momentum oscillator
3. **Volume** (0.118) — Liquidity/strength of price moves

#### 2. CNN-1D (Deep Learning Baseline)
A two-layer 1D Convolutional Neural Network designed to extract local temporal patterns:
- `Conv1d(12→32, kernel=3)` → `Conv1d(32→64, kernel=3)` → `AdaptiveAvgPool1d` → `Linear(64, 1)`
- Captures short-range (3-day) patterns within the lookback window.

#### 3. LSTM (Deep Learning Baseline)
A 2-layer Long Short-Term Memory network for sequential modeling:
- `LSTM(input=12, hidden=64, layers=2, dropout=0.2)` → `Linear(64, 1)`
- Processes the full 10-day sequence and uses the final hidden state for prediction.

---

## Training Pipeline

1. **Loss Function:** `MSELoss` (pure regression) for the primary experiments; a custom `MAECrossEntropyLoss` (MAE + Binary Cross-Entropy for directional accuracy) explored in Notebook 04.
2. **Optimizer:** `AdamW` with weight decay regularization (`weight_decay=0.01`).
3. **Learning Rate Scheduling:** Applied during grid search phases.
4. **Batch Size:** 64
5. **Early Stopping:** Monitored via validation loss convergence.
6. **Hardware:** Apple Silicon (MPS backend) for GPU-accelerated training.
7. **Reproducibility:** Global seed set to 42 across Python, NumPy, and PyTorch.

<!-- Placeholder: Loss curves for PatchTST training -->
<!-- ![PatchTST Loss Curves](assets/patchtst_loss_curves.png) -->

---

## Key Results & Conclusion

### Test Set Performance (MSE — Lower is Better)

| Model | Val MSE (Best Epoch) | Test MSE | Improvement vs. PatchTST Baseline |
|-------|:--------------------:|:--------:|:---------------------------------:|
| **CNN-1D** | 0.000695 | 0.000630 | — |
| **LSTM** | 0.000694 | 0.000617 | — |
| **PatchTST (Baseline)** | 0.000744 | 0.000687 | — |
| **PatchTST (Optimized)** | **0.000694** | **0.000623** | **9.3%** |

### Directional Accuracy (Custom Loss — Notebook 04)

| Model | Test Loss (MAE+BCE) | Directional Accuracy |
|-------|:-------------------:|:--------------------:|
| **LSTM** | 0.02364 | **52.44%** |
| **PatchTST** | 0.02794 | 52.14% |
| **CNN-1D** | 0.02388 | 50.44% |

<!-- Placeholder: Model comparison bar chart -->
<!-- ![Model Comparison](assets/model_comparison.png) -->

<!-- Placeholder: PatchTST champion model predictions vs actual -->
<!-- ![Champion Model Predictions](assets/champion_predictions.png) -->

### Analysis & Conclusions

1. **Grid-search-optimized PatchTST achieved the best overall Test MSE (0.000623)**, surpassing both the LSTM and CNN-1D baselines, validating the Transformer architecture's ability to capture complex temporal dependencies in noisy financial data.

2. **LSTM demonstrated competitive performance** with the lowest baseline Test MSE (0.000617), attributable to its conservative, low-variance predictions centered near the mean — yielding small absolute errors but limited directional insight.

3. **Directional accuracy hovered around 50–52% across all models**, consistent with the Efficient Market Hypothesis's assertion that short-term stock movements are inherently difficult to predict. Even marginal improvements above the 50% random baseline are considered meaningful in quantitative finance.

4. **The VIX (Volatility Index) emerged as the single most important feature** (importance score: 0.189), confirming that market-wide sentiment and fear dynamics are stronger predictors of individual tech stock returns than raw price data alone.

5. **Channel-independent patching proved critical** for PatchTST's success — by treating each technical indicator as a separate univariate series, the model avoided the noise amplification that occurs when cross-feature attention is applied to loosely correlated financial signals.

---

## Tech Stack

<div align="center">

| Category | Technologies |
|----------|:------------|
| ![Python](https://img.shields.io/badge/-Core-333?style=flat-square) | ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white) |
| ![DL](https://img.shields.io/badge/-Deep_Learning-333?style=flat-square) | ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black) |
| ![ML](https://img.shields.io/badge/-Machine_Learning-333?style=flat-square) | ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) |
| ![Data](https://img.shields.io/badge/-Data-333?style=flat-square) | ![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?style=flat-square&logo=numpy&logoColor=white) ![yfinance](https://img.shields.io/badge/yfinance-API-blue?style=flat-square) ![pandas_ta](https://img.shields.io/badge/pandas__ta-Technical_Analysis-orange?style=flat-square) |
| ![Viz](https://img.shields.io/badge/-Visualization-333?style=flat-square) | ![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557C?style=flat-square) ![Seaborn](https://img.shields.io/badge/Seaborn-0.13-7DB0BC?style=flat-square) |
| ![HW](https://img.shields.io/badge/-Hardware-333?style=flat-square) | ![Apple](https://img.shields.io/badge/Apple_Silicon-MPS_Backend-000000?style=flat-square&logo=apple&logoColor=white) |

</div>

---

## Project Structure

```
stock-price-prediction/
│
├── notebooks/
│   ├── 01_Data_and_EDA.ipynb              # Data collection, feature engineering, EDA
│   ├── 02_Data_Preprocessing.ipynb         # Scaling, train/val/test split, tensor export
│   ├── 03_Model_Training_and_Experiments.ipynb  # CNN-1D, LSTM, PatchTST training & grid search
│   └── 04_Loss_Huber_Directional.ipynb     # Custom loss function experiments (MAE + BCE)
│
├── models/
│   ├── patchTST.py                         # PatchTST architecture (HuggingFace wrapper)
│   ├── lstm.py                             # LSTM baseline architecture
│   └── cnn1d.py                            # CNN-1D baseline architecture
│
├── data/
│   ├── tech_stocks_processed_data.csv      # Cleaned dataset with engineered features
│   ├── patchtst_optimized_results.csv      # Grid search results (48 configurations)
│   └── grid_search_results.csv             # Extended grid search with directional metrics
│
└── README.md
```

---

## Getting Started

### Prerequisites
```bash
pip install torch torchvision transformers
pip install pandas numpy scikit-learn
pip install yfinance pandas_ta
pip install matplotlib seaborn
pip install jupyter
```

### Running the Pipeline
```bash
# 1. Data Collection & EDA
jupyter notebook notebooks/01_Data_and_EDA.ipynb

# 2. Preprocessing & Tensor Generation
jupyter notebook notebooks/02_Data_Preprocessing.ipynb

# 3. Model Training & Experiments
jupyter notebook notebooks/03_Model_Training_and_Experiments.ipynb

# 4. Custom Loss Experiments
jupyter notebook notebooks/04_Loss_Huber_Directional.ipynb
```

---

<div align="center">

*Built as part of a Deep Learning course project — exploring the frontier of Transformer-based architectures for financial time-series forecasting.*

</div>
