# ⚡ PyTorch Multi-Stock Quant & Risk Terminal

[![Live Terminal](https://img.shields.io/badge/🚀_LIVE_TERMINAL-STREAMLIT_APP-FF4B4B?style=for-the-badge)](https://utkug-bist-quant-risk-terminal.streamlit.app/) [![Python](https://img.shields.io/badge/🐍_PYTHON-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/) [![Engine](https://img.shields.io/badge/ENGINE-PYTORCH_%7C_QUANTILE_VAR_%7C_XAI-1E293B?style=for-the-badge)](https://pytorch.org/)

[🇬🇧 English](#-overview) • [🇹🇷 Türkçe](#-genel-bakış) • [🧠 Architecture](#-architecture--mimari) • [📁 Structure](#-repository-structure--proje-yapısı) • [⚙️ Setup](#-quick-start--kurulum)

---

## 🇬🇧 Overview

**BIST Multi-Stock Quant & Risk Terminal** is an end-to-end quantitative finance and algorithmic research platform for Borsa Istanbul (BIST) equities. Rather than overfitting on single-stock noise, the system trains on a pooled dataset of **10 liquid BIST-30 sector leaders** (`FROTO`, `THYAO`, `ASELS`, `KCHOL`, `AKBNK`, `TUPRS`, `BIMAS`, `EREGL`, `SISE`, `SAHOL`) alongside macro indicators (**BIST-100**, **USD/TRY**, **Brent**) to automate regime detection, Excess-Alpha signal generation, tail-risk (`5% VaR`) circuit breaking, and Temporal Attention explainability (`XAI`).

🔗 **Live Interactive App:** [utkug-bist-quant-risk-terminal.streamlit.app](https://utkug-bist-quant-risk-terminal.streamlit.app/)

## 🇹🇷 Genel Bakış

**BIST Multi-Stock Quant & Risk Terminal**, Borsa İstanbul (BIST) hisse senetleri için geliştirilmiş uçtan uca bir kantitatif finans ve algoritmik sinyal araştırma platformudur. Sistem, tek bir hissenin fiyat gürültüsünü ezberlemek yerine **10 BIST-30 sektör hissesi** (`FROTO`, `THYAO`, `ASELS`, `KCHOL`, `AKBNK`, `TUPRS`, `BIMAS`, `EREGL`, `SISE`, `SAHOL`) ve makro göstergelerden (**BIST-100**, **USD/TRY**, **Brent**) oluşan ortak havuzda eğitilerek piyasa rejimlerini, Al-Tut (Buy & Hold) üstü Excess-Alpha sinyallerini, kantil tabanlı kuyruk riski (`%5 VaR`) devre kesicisini ve Zamansal Dikkat açıklanabilirliğini (`XAI`) gerçek zamanlı olarak modeller.

🔗 **Canlı Uygulama:** [utkug-bist-quant-risk-terminal.streamlit.app](https://utkug-bist-quant-risk-terminal.streamlit.app/)

---

## 🧠 Architecture / Mimari

| Module / Sekme | Models & Loss Objectives | Financial Objective / Finansal Amaç |
| :--- | :--- | :--- |
| **01. Stock & Live Signal** | `QuantAttentionLSTM` (30d Window), Temporal Attention (αₜ), BCE + Excess-Alpha Loss | Filtering nominal inflation drift to isolate bull/bear regimes and generate live spot/short signals |
| **02. Backtest & Performance** | Look-Ahead Bias Free Engine (t →
