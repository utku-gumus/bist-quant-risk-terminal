<div align="center">

<a href="https://utkug-bist-quant-risk-terminal.streamlit.app/"><img src="https://img.shields.io/badge/🚀%20LIVE%20TERMINAL-STREAMLIT%20APP-FF4B4B?style=for-the-badge" alt="Live Terminal"></a>
<a href="https://github.com/utku-gumus"><img src="https://img.shields.io/badge/🐙%20AUTHOR-UTKU%20GÜMÜŞ-181717?style=for-the-badge" alt="Author"></a>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/🐍%20PYTHON-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
<br>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/ENGINE-PYTORCH%20%7C%20QUANTILE%20VAR%20%7C%20XAI-1E293B?style=for-the-badge" alt="Engine"></a>

<p align="center">
  <a href="#-overview">🇬🇧 English</a> •
  <a href="#-genel-bakış">🇹🇷 Türkçe</a> •
  <a href="#-deep-learning--risk-architecture--derin-öğrenme--risk-mimarisi">🧠 Architecture</a> •
  <a href="#-terminal-preview--ekran-görüntüleri">📸 Preview</a> •
  <a href="#-quick-start--kurulum">⚙️ Setup</a>
</p>

</div>

---

## 🇬🇧 Overview

**BIST Multi-Stock Quant & Risk Terminal** is an interactive, multi-asset quantitative finance and algorithmic research platform built by **Utku Gümüş**. Designed to bridge deep learning architectures with real-time Borsa Istanbul (`yfinance`) and macro-financial data (**BIST-100**, **USD/TRY**, **Brent**), the terminal automates volatility-scaled regime detection, Excess-Alpha signal generation, non-parametric tail-risk (`5% VaR`) circuit breaking, and Temporal Attention explainability (`XAI`) through a dark-mode **Plotly & Streamlit** interface.

## 🇹🇷 Genel Bakış

**Utku Gümüş** tarafından geliştirilen bu terminal; derin öğrenme mimarilerini canlı Borsa İstanbul (`yfinance`) ve makro-finansal verilerle (**BIST-100**, **USD/TRY**, **Brent**) birleştiren etkileşimli bir kantitatif finans araştırma platformudur. Tek bir arayüz üzerinden 10 BIST-30 sektör hissesinden öğrenilen piyasa rejimlerini, Al-Tut (Buy & Hold) üstü Excess-Alpha sinyallerini, kantil tabanlı kuyruk riski (`%5 VaR`) devre kesicisini ve Zamansal Dikkat açıklanabilirliğini (`XAI`) gerçek zamanlı olarak modeller.

---

## 🧠 Deep Learning & Risk Architecture / Derin Öğrenme & Risk Mimarisi

| Module / Sekme | Models & Loss Objectives | Financial Objective / Finansal Amaç |
| :--- | :--- | :--- |
| **01. Stock & Live Signal** | `QuantAttentionLSTM` (30d Window), Temporal Attention (αₜ), BCE + Excess-Alpha Loss | Filtering nominal inflation drift to isolate bull/bear regimes and generate live spot/short signals |
| **02. Backtest & Performance** | Look-Ahead Bias Free Engine (t → t+1), Commission & Turnover Adjustment | Evaluating net strategy equity curves, annualized Sharpe ratio, and Max Drawdown vs. Buy & Hold |
| **03. Risk & Quantile (VaR)** | `QuantilesRiskNet` (GRU), Multi-Quantile Pinball Loss (τ ∈ {0.05, 0.50, 0.95}) | Estimating fat-tail downside risk and triggering automatic cash protection when `5% VaR` breaches limits |
| **04. Attention XAI** | Temporal Attention Weights (αₜ), Uniform Threshold (1/30), Top-K Diagnostics | Opening the deep learning black-box by pinpointing critical historical break days behind each decision |

---

## 📸 Terminal Preview / Ekran Görüntüleri

> 🔴 **Live Interactive App / Canlı Uygulama:** [utkug-bist-quant-risk-terminal.streamlit.app](https://utkug-bist-quant-risk-terminal.streamlit.app/)

---

## 📁 Repository Structure / Proje Yapısı

<pre>
bist-quant-risk-terminal/
├── app.py                   # Multi-tab Streamlit & Plotly terminal with unified decision engine
├── model.py                 # QuantAttentionLSTM & QuantilesRiskNet PyTorch architectures
├── train.py                 # Multi-stock feature engineering & Excess-Alpha training pipeline
├── quant_model_paketi.pth   # Pre-trained model weights & feature scaling parameters
├── requirements.txt         # Production dependencies (torch, streamlit, yfinance, plotly)
├── .gitignore               # Git ignore rules
└── README.md                # Bilingual documentation
</pre>

---

## ⚙️ Quick Start / Kurulum

<pre>
# 1. Clone the repository / Repoyu klonlayın
git clone https://github.com/utku-gumus/bist-quant-risk-terminal.git
cd bist-quant-risk-terminal

# 2. Install dependencies / Bağımlılıkları kurun
pip install -r requirements.txt

# 3. (Optional) Retrain models / Modeli güncel verilerle yeniden eğitin
python train.py

# 4. Launch the terminal / Terminali başlatın
streamlit run app.py
</pre>

---

> **Disclaimer / Yasal Uyarı:** Developed strictly for academic research, quantitative modeling, and portfolio simulation purposes; does not constitute investment advice. / Yalnızca akademik çalışma, kantitatif modelleme ve portföy simülasyonu amacıyla geliştirilmiştir; yatırım tavsiyesi değildir.
