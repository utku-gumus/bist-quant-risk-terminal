# ⚡ PyTorch Multi-Stock Quant & Risk Terminal

[🇬🇧 English](#-english) | [🇹🇷 Türkçe](#-türkçe)

---

## 🇬🇧 English

An end-to-end quantitative research, algorithmic signal generation, and tail-risk modeling terminal for Borsa Istanbul (BIST) equities, built with **PyTorch** and **Streamlit**.

### 🧠 Architecture & Methodology

Rather than overfitting on single-stock price noise, the system trains on a pooled dataset of **10 liquid BIST-30 sector leaders** (`FROTO`, `THYAO`, `ASELS`, `KCHOL`, `AKBNK`, `TUPRS`, `BIMAS`, `EREGL`, `SISE`, `SAHOL`) alongside macro-financial indicators (**BIST-100**, **USD/TRY**, and **Brent Crude Oil**).

#### 1. Signal Network (`QuantAttentionLSTM`)
* **Input Tensor:** A $T=30$ trading-day rolling window of 14 standardized features (relative index strength, 60-day rolling beta, EWMA conditional volatility, volume anomalies, normalized RSI, moving average deviations, and macro returns).
* **Temporal Attention Layer:** Dynamically weighs the 30 hidden states ($h_t$) to isolate regime shifts and structural break days rather than treating all lookback steps equally:
  $$\alpha_t = \frac{\exp\left(v^\top \tanh(W h_t)\right)}{\sum_{k=1}^{30} \exp\left(v^\top \tanh(W h_k)\right)}, \quad c = \sum_{t=1}^{30} \alpha_t h_t$$
* **Volatility-Scaled Regime & Excess-Alpha Objective:** To prevent the network from collapsing into a passive "Buy & Hold" baseline under nominal inflation drift, it is trained on volatility-normalized 10-day regime targets using **Binary Cross-Entropy (BCE)**, a centered **Excess-Alpha** return objective, and spread regularization.

#### 2. Tail-Risk & Quantile Network (`QuantilesRiskNet`)
* **Multi-Quantile Pinball Loss:** Estimates conditional return quantiles ($\tau \in \{0.05, 0.50, 0.95\}$) directly from GRU hidden states without assuming Gaussian normality:
  $$\mathcal{L}_\tau(y, \hat{y}_\tau) = \max\Big((\tau - 1)(y - \hat{y}_\tau),\; \tau(y - \hat{y}_\tau)\Big)$$
* **VaR Circuit Breaker:** Automatically shifts spot equity exposure to cash whenever the predicted next-day **5% Value-at-Risk (VaR)** breaches the user-defined drawdown threshold.

### 🖥️ Terminal Modules

1. **Stock & Live Signal:** Displays the next-day regime score ($[-1, +1]$), VaR-filtered execution signal, and a 10-day rolling regime diagnostic table.
2. **Backtest & Performance:** Evaluates out-of-sample equity curves without look-ahead bias ($t$ close signal matched with $t+1$ return), incorporating transaction costs, turnover, annualized Sharpe ratio, and Maximum Drawdown (MDD).
3. **Risk & Quantile (VaR):** Tracks daily EWMA volatility, next-day 5% VaR thresholds, and historical exceedance calibration across the 90% confidence corridor.
4. **Attention XAI:** Addresses black-box opacity by visualizing day-by-day attention weights ($\alpha_t$) over the 30-day window and highlighting key inflection dates.

### 📂 Project Structure

```text
bist-quant-risk-terminal/
├── app.py                   # Multi-tab Streamlit dashboard & unified decision engine
├── model.py                 # QuantAttentionLSTM & QuantilesRiskNet architectures
├── train.py                 # Multi-stock feature engineering & custom loss training loop
├── quant_model_paketi.pth   # Pre-trained model weights & feature scaling statistics
├── requirements.txt         # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # Bilingual documentation

[![Live Terminal](https://img.shields.io/badge/https://utkug-bist-quant-risk-terminal.streamlit.app/-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](CANLI_LINKIN)
