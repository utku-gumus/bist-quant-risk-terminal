# ⚡ PyTorch Multi-Stock Quant & Risk Terminal

[![Live Terminal](https://img.shields.io/badge/Streamlit-Live_Terminal_%7C_Canlı_Uygulama-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://utkug-bist-quant-risk-terminal.streamlit.app/)

[🇬🇧 English](#-english) | [🇹🇷 Türkçe](#-türkçe)

---

## 🇬🇧 English

An end-to-end quantitative research, algorithmic signal generation, and tail-risk modeling terminal for Borsa Istanbul (BIST) equities, built with **PyTorch** and **Streamlit**.

🔗 **Live Interactive App:** [utkug-bist-quant-risk-terminal.streamlit.app](https://utkug-bist-quant-risk-terminal.streamlit.app/)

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
```

### 🚀 Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/utku-gumus/bist-quant-risk-terminal.git](https://github.com/utku-gumus/bist-quant-risk-terminal.git)
cd bist-quant-risk-terminal

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain models on updated market data
python train.py

# 4. Launch the Streamlit terminal
streamlit run app.py
```

---

## 🇹🇷 Türkçe

Borsa İstanbul (BIST) hisse senetleri için **Zamansal Dikkat Mekanizmalı Derin Öğrenme (`QuantAttentionLSTM`)**, **Kantil Risk Modellemesi (`QuantilesRiskNet`)** ve **Açıklanabilir Yapay Zekâ (Temporal Attention XAI)** yaklaşımlarını birleştiren uçtan uca kantitatif araştırma ve backtest terminali.

🔗 **Canlı İnteraktif Uygulama:** [utkug-bist-quant-risk-terminal.streamlit.app](https://utkug-bist-quant-risk-terminal.streamlit.app/)

### 🧠 Mimari Yapı ve Metodoloji

Sistem, tek bir hissenin fiyat gürültüsünü ezberlemek yerine **10 farklı BIST-30 sektör hissesinden** (`FROTO`, `THYAO`, `ASELS`, `KCHOL`, `AKBNK`, `TUPRS`, `BIMAS`, `EREGL`, `SISE`, `SAHOL`) oluşan ortak havuzda makro ve mikro piyasa rejimlerini öğrenir.

#### 1. Sinyal Ağı (`QuantAttentionLSTM`)
* **Girdi Penceresi:** Son $T=30$ işlem gününe ait 14 boyutlu normalize özellik matrisi (göreceli endeks gücü, 60 günlük kayan beta, EWMA koşullu volatilite, hacim şokları, normalize RSI, hareketli ortalama sapmaları ile **BIST100**, **USD/TRY** ve **Brent Petrol** getirileri).
* **Temporal Attention Katmanı:** Son 30 günün gizli durumlarına ($h_t$) eşit ağırlık vermek yerine kırılma günlerini öne çıkaran dikkat ağırlıkları:
  $$\alpha_t = \frac{\exp\left(v^\top \tanh(W h_t)\right)}{\sum_{k=1}^{30} \exp\left(v^\top \tanh(W h_k)\right)}, \quad c = \sum_{t=1}^{30} \alpha_t h_t$$
* **Volatilite Ölçekli Rejim Hedefi & Excess-Alpha Kaybı:** Nominal enflasyon trendi (drift) nedeniyle modelin pasif "Al-Tut" stratejisine yapışmasını önlemek amacıyla; her hissenin kendi EWMA oynaklığına göre ölçeklenmiş 10 günlük trend/çöküş hedefleri üzerinde **Binary Cross-Entropy (BCE)**, merkezlenmiş **Excess-Alpha** getirisi ve dağılım düzenleyici (spread regularization) kayıp fonksiyonuyla eğitilmiştir.

#### 2. Risk ve Kuyruk Dağılımı Ağı (`QuantilesRiskNet`)
* **Multi-Quantile Pinball Loss:** Normal dağılım varsayımı yapmadan getiri dağılımının alt ve üst kuyruklarını ($\tau \in \{0.05, 0.50, 0.95\}$) doğrudan tahmin eder:
  $$\mathcal{L}_\tau(y, \hat{y}_\tau) = \max\Big((\tau - 1)(y - \hat{y}_\tau),\; \tau(y - \hat{y}_\tau)\Big)$$
* **VaR Devre Kesici Entegrasyonu:** Tahmin edilen yarınki `%5 Riske Maruz Değer (VaR)` eşiği kullanıcı tarafından belirlenen risk sınırını aştığında spot pozisyonu otomatik olarak nakde çeker.

### 🖥️ Terminal Sekmeleri

1. **Stock & Canlı Sinyal:** Seçilen varlık için yarınki rejim skorunu ($[-1, +1]$), VaR filtresinden geçmiş işlem kararını ve son 10 işlem gününün rejim tablosunu sunar.
2. **Backtest & Performans:** İleriye dönük veri sızıntısı (look-ahead bias) olmadan $t$ günü kapanış sinyalini $t+1$ getirisiyle eşleştirir; komisyon, devir hızı (turnover), yıllıklandırılmış Sharpe oranı ve Max Drawdown karşılaştırması yapar.
3. **Risk & Kantil (VaR):** Günlük EWMA volatilitesini, yarınki kötü senaryo (`%5 VaR`) eşiğini ve geçmiş kantil kalibrasyon (exceedance) testini görselleştirir.
4. **Attention XAI:** Karar mekanizmasındaki "kara kutu" problemini aşmak için son 30 günün karar üzerindeki yüzdesel etkisini ve kritik kırılma tarihlerini raporlar.

### 🚀 Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonlayın
git clone [https://github.com/utku-gumus/bist-quant-risk-terminal.git](https://github.com/utku-gumus/bist-quant-risk-terminal.git)
cd bist-quant-risk-terminal

# 2. Gerekli kütüphaneleri kurun
pip install -r requirements.txt

# 3. (Opsiyonel) Modeli güncel verilerle yeniden eğitin
python train.py

# 4. Streamlit terminalini başlatın
streamlit run app.py
```

---

> **Disclaimer / Yasal Uyarı:** This software is developed strictly for academic research, econometric/quantitative modeling, and portfolio simulation purposes. It does not constitute financial or investment advice. / Bu yazılım yalnızca akademik çalışma, ekonometrik/kantitatif modelleme ve portföy simülasyonu amacıyla geliştirilmiştir; yatırım tavsiyesi niteliği taşımaz.
