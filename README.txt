# ⚡ PyTorch Multi-Stock Quant & Risk Terminal

Borsa İstanbul (BIST) hisse senetleri için **Zamansal Dikkat Mekanizmalı Derin Öğrenme (`QuantAttentionLSTM`)**, **Kantil Risk Modellemesi (`QuantilesRiskNet`)** ve **Açıklanabilir Yapay Zekâ (Temporal Attention XAI)** yaklaşımlarını birleştiren uçtan uca kantitatif araştırma ve backtest terminali.

---

## 🧠 Mimari Yapı ve Metodoloji

Sistem, tek bir hissenin fiyat gürültüsünü ezberlemek yerine **10 farklı BIST-30 sektör hissesinden** (`FROTO`, `THYAO`, `ASELS`, `KCHOL`, `AKBNK`, `TUPRS`, `BIMAS`, `EREGL`, `SISE`, `SAHOL`) oluşan ortak havuzda makro ve mikro piyasa rejimlerini öğrenir.

### 1. Sinyal Ağı (`QuantAttentionLSTM`)
* **Girdi Penceresi:** Son $T=30$ işlem gününe ait 14 boyutlu normalize özellik matrisi (göreceli endeks gücü, 60 günlük kayan beta, EWMA koşullu volatilite, hacim şokları, RSI, hareketli ortalama sapmaları ile **BIST100**, **USD/TRY** ve **Brent Petrol** getirileri).
* **Temporal Attention Katmanı:** Son 30 günün gizli durumlarına ($h_t$) eşit ağırlık vermek yerine kırılma günlerini öne çıkaran dikkat ağırlıkları:
  $$\alpha_t = \frac{\exp\left(v^\top \tanh(W h_t)\right)}{\sum_{k=1}^{30} \exp\left(v^\top \tanh(W h_k)\right)}, \quad c = \sum_{t=1}^{30} \alpha_t h_t$$
* **Volatilite Ölçekli Rejim Hedefi & Excess-Alpha Kaybı:** Nominal enflasyon trendi (drift) nedeniyle modelin pasif "Al-Tut" stratejisine yapışmasını önlemek amacıyla; her hissenin kendi EWMA oynaklığına göre ölçeklenmiş 10 günlük trend/çöküş hedefleri üzerinde **Binary Cross-Entropy (BCE)**, merkezlenmiş **Excess-Alpha** getirisi ve dağılım düzenleyici (spread regularization) kayıp fonksiyonuyla eğitilmiştir.

### 2. Risk ve Kuyruk Dağılımı Ağı (`QuantilesRiskNet`)
* **Multi-Quantile Pinball Loss:** Normal dağılım varsayımı yapmadan getiri dağılımının alt ve üst kuyruklarını ($\tau \in \{0.05, 0.50, 0.95\}$) doğrudan tahmin eder:
  $$\mathcal{L}_\tau(y, \hat{y}_\tau) = \max\Big((\tau - 1)(y - \hat{y}_\tau),\; \tau(y - \hat{y}_\tau)\Big)$$
* **VaR Devre Kesici Entegrasyonu:** Tahmin edilen yarınki `%5 Riske Maruz Değer (VaR)` eşiği kullanıcı tarafından belirlenen risk sınırını aştığında spot pozisyonu otomatik olarak nakde çeker.

---

## 🖥️ Terminal Sekmeleri

1. **Stock & Canlı Sinyal:** Seçilen varlık için yarınki rejim skorunu ($[-1, +1]$), VaR filtresinden geçmiş işlem kararını ve son 10 işlem gününün rejim tablosunu sunar.
2. **Backtest & Performans:** İleriye dönük veri sızıntısı (look-ahead bias) olmadan $t$ günü kapanış sinyalini $t+1$ getirisiyle eşleştirir; komisyon, devir hızı (turnover), yıllıklandırılmış Sharpe oranı ve Max Drawdown karşılaştırması yapar.
3. **Risk & Kantil (VaR):** Günlük EWMA volatilitesini, yarınki kötü senaryo (`%5 VaR`) eşiğini ve geçmiş kantil kalibrasyon (exceedance) testini görselleştirir.
4. **Attention XAI:** Karar mekanizmasındaki "kara kutu" problemini aşmak için son 30 günün karar üzerindeki yüzdesel etkisini ve kritik kırılma tarihlerini raporlar.

---

## 📂 Proje Yapısı

```text
bist-quant-terminal/
├── app.py                   # Çok sekmeli Streamlit arayüzü ve ortak karar motoru
├── model.py                 # QuantAttentionLSTM ve QuantilesRiskNet mimarileri
├── train.py                 # Çoklu hisse veri hazırlığı ve özel kayıp fonksiyonlu eğitim
├── quant_model_paketi.pth   # Eğitilmiş model ağırlıkları ve ölçekleme parametreleri
├── requirements.txt         # Python bağımlılıkları
├── .gitignore               # Git hariç tutma kuralları
└── README.md                # Proje dokümantasyonu