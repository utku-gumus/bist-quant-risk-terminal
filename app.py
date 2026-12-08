import streamlit as st
import pandas as pd
import numpy as np
import torch
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model import QuantAttentionLSTM, QuantilesRiskNet
from train import özellikler

st.set_page_config(
    page_icon="⚡",
    page_title="PYTORCH ADVANCED QUANT TERMINAL",
    layout="wide",
)

# --- SIDEBAR: EKONOMETRİ TERMİNALİ TARZI YOĞUN KONTROL PANELİ ---
st.sidebar.markdown("### ----KANTİTATİF GİRDİLER----")
tickers = st.sidebar.text_input("VARLIK KODU GİRİNİZ (TICKER):", value="FROTO.IS").strip().upper()
start_date = st.sidebar.date_input("BAŞLANGIÇ TARİHİNİ GİRİNİZ:", pd.to_datetime("2018-01-01"))
end_date = st.sidebar.date_input("BİTİŞ TARİHİNİ GİRİNİZ:", pd.to_datetime("today"))

st.sidebar.markdown("---")
st.sidebar.markdown("### SİNYAL & BACKTEST GİRDİLERİ")
strateji_modu = st.sidebar.radio(
    "POZİSYON YÖNÜ SEÇİNİZ:",
    ["SADECE LONG (BIST SPOT)", "LONG + SHORT (ÇİFT YÖNLÜ)"]
)
sinyal_esigi = st.sidebar.slider(
    "REJİM EŞİK DEĞERİ (AYI FİLTRESİ):",
    min_value=0.00, max_value=0.60, value=0.15, step=0.05
)
var_kesici_yuzde = st.sidebar.slider(
    "VaR DEVRE KESİCİ EŞİĞİ (%):",
    min_value=2.0, max_value=10.0, value=5.5, step=0.5
)
komisyon_yuzde = st.sidebar.slider(
    "İŞLEM KOMİSYONU (%):",
    min_value=0.00, max_value=0.50, value=0.10, step=0.02
)
baslangic_sermayesi = st.sidebar.number_input(
    "BAŞLANGIÇ SERMAYESİ (TL):",
    min_value=1000, max_value=50_000_000, value=100_000, step=10_000
)

st.sidebar.markdown("---")
st.sidebar.markdown("### RİSK & XAI GİRDİLERİ")
risk_pencere_gun = st.sidebar.slider(
    "RİSK KORİDORU PENCERESİ (GÜN):",
    min_value=30, max_value=250, value=120, step=10
)
top_xai_gun = st.sidebar.slider(
    "XAI KRİTİK GÜN SAYISI (TOP-K):",
    min_value=3, max_value=15, value=5, step=1
)

st.sidebar.markdown("---")
if st.sidebar.button("VERİLERİ & ÖNBELLEĞİ YENİLE", use_container_width=True):
    st.cache_data.clear()
    st.rerun()


# --- MODEL VE VERİ YÜKLEME ---
@st.cache_resource
def model_yükle(dosya_yolu="quant_model_paketi.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paket = torch.load(dosya_yolu, map_location=device, weights_only=False)

    paket["scaler_mean"] = torch.as_tensor(paket["scaler_mean"], dtype=torch.float32)
    paket["scaler_std"]  = torch.as_tensor(paket["scaler_std"], dtype=torch.float32)

    sinyal_model = QuantAttentionLSTM(n_features=paket["n_features"], hidden_dim=64).to(device)
    sinyal_model.load_state_dict(paket["sinyal_state_dict"])
    sinyal_model.eval()

    risk_model = QuantilesRiskNet(n_features=paket["n_features"], hidden_dim=64).to(device)
    risk_model.load_state_dict(paket["risk_state_dict"])
    risk_model.eval()

    return device, paket, risk_model, sinyal_model


@st.cache_data(ttl=3600)
def veri_çek(hisse, baslangic, bitis):
    semboller = {hisse: "ASSET", "XU100.IS": "BIST", "TRY=X": "USD", "BZ=F": "BRENT"}
    raw = yf.download(tickers=list(semboller.keys()), start=baslangic, end=bitis, progress=False)
    if raw.empty or hisse not in raw["Close"].columns:
        return pd.DataFrame(), pd.Series(dtype=float)
    close_df = raw["Close"].rename(columns=semboller).ffill().dropna()
    vol_series = raw["Volume"][hisse].reindex(close_df.index).ffill()
    return close_df, vol_series


def pozisyon_hesapla(skor_arr: np.ndarray, q05_arr: np.ndarray, esik: float, mod: str, var_limit: float) -> np.ndarray:
    """Tüm sekmelerde tutarlı karar üretmek için ortak rejim + VaR devre kesici motoru."""
    if mod == "SADECE LONG (BIST SPOT)":
        poz = np.where(skor_arr > -esik, 1.0, 0.0)
        poz = np.where(q05_arr < var_limit, 0.0, poz)
    else:
        # Çift yönlü mod: +esik üstü Long, -esik altı Short, arası Nakit
        poz = np.zeros_like(skor_arr)
        poz = np.where(skor_arr > esik, 1.0, poz)
        poz = np.where(skor_arr < -esik, -1.0, poz)
    return poz

device, paket, risk_model, sinyal_model = model_yükle()

egitim_havuzu_bilgi = (
    f"{len(paket['egitim_hisseleri'])} BIST-30 Hissesi"
    if "egitim_hisseleri" in paket
    else paket.get("ana_hisse", "Multi-Stock")
)

with st.sidebar.expander("SİSTEM & MODEL ALTYAPISI", expanded=True):
    st.markdown(f"**Donanım:** `{str(device).upper()}`")
    st.markdown(f"**Eğitim Havuzu:** `{egitim_havuzu_bilgi}`")
    st.markdown("**Sinyal Ağı:** `Attention-LSTM (64d)`")
    st.markdown("**Risk Ağı:** `Quantile-GRU (64d)`")
    st.markdown(f"**Pencere / Özellik:** `{paket['seq_len']} gün / {paket['n_features']} sütun`")

st.sidebar.caption("Akademik ve kantitatif araştırma amaçlıdır. Yatırım tavsiyesi değildir.")

# --- ANA BAŞLIK ---
st.title("PYTORCH MULTI-STOCK QUANT & RISK TERMINAL")
st.caption(
    f"Derin Öğrenme Tabanlı Algoritmik Sinyal, Kantil Risk (VaR) ve Zamansal Açıklanabilirlik (XAI) | "
    f"Aktif Donanım: {str(device).upper()}"
)
st.markdown("---")

try:
    close_df, vol_series = veri_çek(tickers, start_date, end_date)
except Exception:
    st.error("VERİLER ÇEKİLEMEDİ. HİSSE KODUNU (ÖRN: FROTO.IS) VE İNTERNET BAĞLANTISINI KONTROL EDİN.")
    st.stop()

if close_df.empty:
    st.error(f"'{tickers}' İÇİN GEÇERLİ VERİ BULUNAMADI. BIST HİSSELERİ İÇİN SONUNA '.IS' EKLEYİN.")
    st.stop()

X_df, _, tarihler = özellikler(close_df, vol_series, egitim_mi=False)
seq_len = paket["seq_len"]

if len(X_df) < seq_len + 5:
    st.warning("SEÇİLEN TARİH ARALIĞINDA MODEL İÇİN YETERLİ İŞLEM GÜNÜ YOK (EN AZ ~100 GÜN GEREKİR).")
    st.stop()

# --- ORTAK TAHMİN MOTORU (INFERENCE) ---
X_tensor = torch.tensor(X_df.values, dtype=torch.float32)
X_scaled = torch.clamp((X_tensor - paket["scaler_mean"]) / paket["scaler_std"], min=-5.0, max=5.0)
pencereler = X_scaled.unfold(0, seq_len, 1).permute(0, 2, 1).to(device)

with torch.no_grad():
    poz_tensor, attn_tensor = sinyal_model(pencereler)
    kantil_tensor = risk_model(pencereler)

pozisyonlar      = poz_tensor.squeeze(-1).cpu().numpy()
attn_weights     = attn_tensor.cpu().numpy()
kantiller        = kantil_tensor.cpu().numpy()
tahmin_tarihleri = tarihler[seq_len - 1:]

# Tüm günler için ortak karar vektörü (Tab 1, Tab 2 ve Tab 4 senkronize)
var_esik_ondalik = -var_kesici_yuzde / 100.0
tum_pozisyonlar  = pozisyon_hesapla(
    pozisyonlar, kantiller[:, 0], sinyal_esigi, strateji_modu, var_esik_ondalik
)

# Backtest ortak dizileri (son günün yarınki getirisi henüz oluşmadığı için [:-1])
bt_tarih = tahmin_tarihleri[:-1]
bt_ret   = close_df["ASSET"].pct_change().shift(-1).reindex(bt_tarih).fillna(0.0).values
bt_poz   = tum_pozisyonlar[:-1]

komisyon_orani = komisyon_yuzde / 100.0
poz_degisim    = np.abs(np.diff(bt_poz, prepend=0.0))
strateji_ret   = bt_poz * bt_ret - komisyon_orani * poz_degisim
strateji_kum   = np.cumprod(1.0 + strateji_ret)
al_tut_kum     = np.cumprod(1.0 + bt_ret)

# --- 4 SEKMELİ ANA TERMİNAL ---
tab1, tab2, tab3, tab4 = st.tabs([
    "STOCK & CANLI SİNYAL",
    "BACKTEST & PERFORMANS",
    "RİSK & KANTİL (VaR)",
    "ATTENTION XAI"
])

# ==============================================================================
# TAB 1: STOCK & CANLI SİNYAL
# ==============================================================================
with tab1:
    st.subheader(f"{tickers} — DERİN ÖĞRENME PİYASA SİNYAL MODELİ")

    with st.expander("📘 QuantAttentionLSTM & Rejim Filtresi Nedir? (Teori ve Yorumlama)", expanded=False):
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("**1. Zamansal Dikkat (Temporal Attention) Mekanizması**")
            st.latex(r"\alpha_t = \frac{\exp\left(v^\top \tanh(W h_t)\right)}{\sum_{k=1}^{T} \exp\left(v^\top \tanh(W h_k)\right)}, \quad c = \sum_{t=1}^{T} \alpha_t h_t")
            st.markdown("""
            * Son $T=30$ işlem gününün gizli durumlarına ($h_t$) eşit ağırlık vermek yerine kırılma günlerini öne çıkarır.
            * Makro göstergeler (**BIST100, USD/TRY, Brent**) ve volatilite ölçekli momentum özelliklerini birlikte işler.
            """)
        with col_t2:
            st.markdown("**2. Rejim Sınıflandırma & VaR Devre Kesici Kuralı**")
            st.latex(r"p_t = \mathbb{I}\!\left(\hat{s}_t > -\theta_{\text{rejim}}\right) \cdot \mathbb{I}\!\left(\hat{q}_{0.05, t} \ge -\theta_{\text{VaR}}\right)")
            st.markdown("""
            * Boğa ve normal piyasa rejimlerinde **tam güç (`1.0`)** pozisyonda kalarak bileşik getiriyi korur.
            * Ayı rejimi tespit edildiğinde veya `%5 VaR` kuyruk riski eşiği aşıldığında otomatik **NAKİT (`0.0`)** moduna geçer.
            """)
        st.info(
            f"**Önemli Yorumlama Kuralı:** Model çıktısı $[-1, +1]$ aralığında bir rejim skorudur. "
            f"Skor `-{sinyal_esigi:.2f}` eşiğinin üzerinde kaldığı ve yarınki `%5 VaR` kayıp tahmini "
            f"`-{var_kesici_yuzde:.1f}%` sınırını aşmadığı sürece sistem **LONG (AL)** pozisyonunu korur."
        )

    son_fiyat     = float(close_df["ASSET"].iloc[-1])
    onceki_fiyat  = float(close_df["ASSET"].iloc[-2])
    gunluk_deg    = (son_fiyat / onceki_fiyat - 1.0) * 100.0
    canli_sinyal  = float(pozisyonlar[-1])
    canli_poz     = float(tum_pozisyonlar[-1])
    canli_q05_pct = float(kantiller[-1, 0]) * 100.0

    if canli_poz > 0:
        karar = "LONG (AL)"
    elif canli_poz < 0:
        karar = "SHORT (SAT)"
    elif canli_q05_pct < -var_kesici_yuzde:
        karar = "NAKİT (VaR KORUMA)"
    else:
        karar = "NAKİT (AYI REJİMİ)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AKTİF VARLIK", tickers)
    c2.metric("SON KAPANIŞ", f"{son_fiyat:.2f} TL", f"{gunluk_deg:+.2f}%")
    c3.metric("YARINKİ REJİM SKORU", f"{canli_sinyal:+.4f}")
    c4.metric("FİLTRELENMİŞ KARAR", karar)

    st.markdown("#### SON 10 İŞLEM GÜNÜ SİNYAL VE REJİM TABLOSU")
    son10_tarih  = tahmin_tarihleri[-10:]
    son10_fiyat  = close_df["ASSET"].reindex(son10_tarih).values
    son10_getiri = close_df["ASSET"].pct_change().reindex(son10_tarih).fillna(0.0).values * 100.0
    son10_vol    = X_df["ewma_cond_vol"].reindex(son10_tarih).values * 100.0
    son10_ham    = pozisyonlar[-10:]
    son10_q05    = kantiller[-10:, 0] * 100.0
    son10_filt   = tum_pozisyonlar[-10:]

    aksiyonlar = []
    for p, q in zip(son10_filt, son10_q05):
        if p > 0:
            aksiyonlar.append("LONG")
        elif p < 0:
            aksiyonlar.append("SHORT")
        elif q < -var_kesici_yuzde:
            aksiyonlar.append("NAKİT (VaR)")
        else:
            aksiyonlar.append("NAKİT")

    tablo_sinyal = pd.DataFrame({
        "Tarih": [t.strftime("%Y-%m-%d") for t in son10_tarih],
        "Kapanış (TL)": np.round(son10_fiyat, 2),
        "Günlük Getiri (%)": np.round(son10_getiri, 2),
        "EWMA Volatilite (%)": np.round(son10_vol, 2),
        "%5 VaR Tahmini (%)": np.round(son10_q05, 2),
        "Ham Rejim Skoru": np.round(son10_ham, 4),
        "Pozisyon": np.round(son10_filt, 2),
        "Aksiyon": aksiyonlar,
    }).iloc[::-1]
    st.dataframe(tablo_sinyal, use_container_width=True, hide_index=True)

    fig_fiyat = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"{tickers} Fiyat ve 20 Günlük Hareketli Ortalama", "Model Rejim Skoru [-1, +1] ve Ayı Eşiği")
    )
    fig_fiyat.add_trace(go.Scatter(
        x=close_df.index, y=close_df["ASSET"],
        mode="lines", name=tickers, line=dict(color="#00CC96", width=2)
    ), row=1, col=1)
    fig_fiyat.add_trace(go.Scatter(
        x=close_df.index, y=close_df["ASSET"].rolling(20).mean(),
        mode="lines", name="20G Ort.", line=dict(color="#FFA15A", width=1.4, dash="dot")
    ), row=1, col=1)
    fig_fiyat.add_trace(go.Scatter(
        x=tahmin_tarihleri, y=pozisyonlar,
        mode="lines", name="Rejim Skoru", line=dict(color="#636EFA", width=1.3),
        fill="tozeroy", fillcolor="rgba(99, 110, 250, 0.18)"
    ), row=2, col=1)
    fig_fiyat.add_hline(y=-sinyal_esigi, line_dash="dash", line_color="#EF553B", row=2, col=1)
    fig_fiyat.update_layout(template="plotly_dark", height=540, hovermode="x unified")
    st.plotly_chart(fig_fiyat, use_container_width=True)

# ==============================================================================
# TAB 2: BACKTEST & PERFORMANS
# ==============================================================================
with tab2:
    st.subheader("KOMİSYON DÜZELTMELİ PORTFÖY SİMÜLASYONU (BACKTEST)")

    with st.expander("📘 Dinamik Pozisyonlama ve Performans Metrikleri (Teori ve Formüller)", expanded=False):
        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("**1. Komisyon ve Devir Hızı (Turnover) Düzeltmeli Getiri**")
            st.latex(r"R_t^{\text{net}} = p_t \cdot r_{t+1} - c \cdot |p_t - p_{t-1}|")
            st.markdown("""
            * $p_t$: Gün sonunda belirlenen net rejim ağırlığı, $r_{t+1}$: Ertesi gün gerçekleşen getiri.
            * $c$: Tek yönlü işlem komisyonu ve kayma (slippage) maliyeti; gereksiz rejim değişimlerini cezalandırır.
            """)
        with col_b2:
            st.markdown("**2. Yıllıklandırılmış Sharpe Oranı ve Maksimum Düşüş (MDD)**")
            st.latex(r"\text{Sharpe} = \frac{\mathbb{E}[R_t^{\text{net}}]}{\sigma(R_t^{\text{net}})} \sqrt{252}, \quad \text{MDD} = \min_t \left(\frac{W_t}{\max_{\tau \le t} W_\tau} - 1\right)")
            st.markdown("""
            * Getiriyi üstlenilen oynaklık (volatilite) başına birim getiri olarak ölçer.
            * Zirveden dibe en derin sermaye erimesini (Drawdown) takip eder.
            """)
        st.info(
            "**Önemli Yorumlama Kuralı:** Backtest motoru ileriye dönük veri sızıntısını (look-ahead bias) "
            "önlemek için $t$ günü kapanışında üretilen sinyali $t+1$ getirisiyle eşleştirir. Sol menüden "
            "**Rejim Eşik Değeri** ve **VaR Devre Kesici Eşiği** ayarlarını oynatarak koruma hassasiyetini test edebilirsiniz."
        )

    sharpe_str = (np.mean(strateji_ret) / (np.std(strateji_ret) + 1e-8)) * np.sqrt(252)
    sharpe_bh  = (np.mean(bt_ret) / (np.std(bt_ret) + 1e-8)) * np.sqrt(252)

    zirve_str  = np.maximum.accumulate(strateji_kum)
    max_dd_str = np.min((strateji_kum / zirve_str) - 1.0) * 100.0

    zirve_bh   = np.maximum.accumulate(al_tut_kum)
    max_dd_bh  = np.min((al_tut_kum / zirve_bh) - 1.0) * 100.0

    son_bakiye_str  = baslangic_sermayesi * strateji_kum[-1]
    son_bakiye_bh   = baslangic_sermayesi * al_tut_kum[-1]
    aktif_gun_orani = np.mean(np.abs(bt_poz) > 0) * 100.0
    ort_turnover    = np.mean(poz_degisim) * 100.0

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("STRATEJİ KÜMÜLATİF GETİRİ", f"%{(strateji_kum[-1] - 1) * 100:.1f}", f"{son_bakiye_str:,.0f} TL")
    b2.metric("AL-TUT (BUY & HOLD)", f"%{(al_tut_kum[-1] - 1) * 100:.1f}", f"{son_bakiye_bh:,.0f} TL")
    b3.metric("YILLIK SHARPE ORANI", f"{sharpe_str:.2f}", f"Al-Tut: {sharpe_bh:.2f}")
    b4.metric("MAX DRAWDOWN (MDD)", f"%{max_dd_str:.1f}", f"Al-Tut: %{max_dd_bh:.1f}")

    st.markdown("#### STRATEJİ VS. BENCHMARK (AL-TUT) PERFORMANS KARNESİ")
    tablo_bt = pd.DataFrame({
        "Metrik": [
            "Başlangıç Sermayesi (TL)",
            "Dönem Sonu Portföy Değeri (TL)",
            "Toplam Net Getiri (%)",
            "Yıllıklandırılmış Sharpe Oranı",
            "Maksimum Düşüş / Max Drawdown (%)",
            "Piyasada Aktif Kalma Oranı (%)",
            "Günlük Ortalama Pozisyon Değişimi / Turnover (%)"
        ],
        "PyTorch Attention-LSTM Stratejisi": [
            f"{baslangic_sermayesi:,.0f} TL",
            f"{son_bakiye_str:,.0f} TL",
            f"%{(strateji_kum[-1] - 1) * 100:.2f}",
            f"{sharpe_str:.3f}",
            f"%{max_dd_str:.2f}",
            f"%{aktif_gun_orani:.1f}",
            f"%{ort_turnover:.2f}"
        ],
        "Pasif Al-Tut (Buy & Hold)": [
            f"{baslangic_sermayesi:,.0f} TL",
            f"{son_bakiye_bh:,.0f} TL",
            f"%{(al_tut_kum[-1] - 1) * 100:.2f}",
            f"{sharpe_bh:.3f}",
            f"%{max_dd_bh:.2f}",
            "%100.0",
            "%0.00"
        ]
    })
    st.dataframe(tablo_bt, use_container_width=True, hide_index=True)

    fig_bt = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=("Kümülatif Sermaye Büyüme Eğrisi (TL)", "Strateji Drawdown / Zirveden Düşüş (%)")
    )
    fig_bt.add_trace(go.Scatter(
        x=bt_tarih, y=strateji_kum * baslangic_sermayesi,
        name="PyTorch Strateji (Net)", line=dict(color="#00CC96", width=2.2)
    ), row=1, col=1)
    fig_bt.add_trace(go.Scatter(
        x=bt_tarih, y=al_tut_kum * baslangic_sermayesi,
        name="Al-Tut (Benchmark)", line=dict(color="#636EFA", width=1.8, dash="dash")
    ), row=1, col=1)
    fig_bt.add_trace(go.Scatter(
        x=bt_tarih, y=((strateji_kum / zirve_str) - 1.0) * 100.0,
        name="Drawdown (%)", line=dict(color="#EF553B", width=1.2),
        fill="tozeroy", fillcolor="rgba(239, 85, 59, 0.25)"
    ), row=2, col=1)
    fig_bt.update_layout(template="plotly_dark", height=540, hovermode="x unified")
    st.plotly_chart(fig_bt, use_container_width=True)

# ==============================================================================
# TAB 3: RİSK & KANTİL ANALİZİ (VaR)
# ==============================================================================
with tab3:
    st.subheader("KANTİL REGRESYON & RİSK KORİDORU ANALİZİ (QuantilesRiskNet)")

    with st.expander("📘 Multi-Quantile Pinball Loss ve VaR Nedir? (Teori ve Yorumlama)", expanded=False):
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.markdown("**1. Asimetrik Kantil Kayıp Fonksiyonu (Pinball Loss)**")
            st.latex(r"\mathcal{L}_\tau(y, \hat{y}_\tau) = \max\Big((\tau - 1)(y - \hat{y}_\tau),\; \tau(y - \hat{y}_\tau)\Big)")
            st.markdown("""
            * Ortalama getiri yerine dağılımın kuyruklarını ($\tau \in \{0.05, 0.50, 0.95\}$) doğrudan öğrenir.
            * Piyasa getirilerindeki kalın kuyruk (fat-tail) ve asimetrik oynaklık kümelenmelerini yakalar.
            """)
        with col_r2:
            st.markdown("**2. Dinamik Riske Maruz Değer (Parametrik Olmayan VaR)**")
            st.latex(r"\mathbb{P}\left(r_{t+1} < \hat{q}_{0.05, t+1} \mid \mathcal{F}_t\right) = 0.05")
            st.markdown("""
            * Normal dağılım varsayımı yapmadan GRU gizli durumlarından koşullu güven aralığı üretir.
            * Teorik olarak gerçekleşen getirilerin **%90'ının** $[q_{0.05}, q_{0.95}]$ koridoru içinde kalması beklenir.
            """)
        st.info(
            "**Önemli Yorumlama Kuralı:** `%5 VaR` değeri, yarın piyasanın en kötü %5'lik senaryoya girmesi "
            "durumunda beklenen kayıp eşiğini gösterir ve Backtest sekmesindeki devre kesiciyi doğrudan besler."
        )

    q05_yarin, q50_yarin, q95_yarin = kantiller[-1] * 100.0
    guncel_vol = float(X_df["ewma_cond_vol"].iloc[-1]) * 100.0

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("YARIN %5 VaR (KÖTÜ SENARYO)", f"{q05_yarin:+.2f}%")
    r2.metric("YARIN MEDYAN BEKLENTİ (%50)", f"{q50_yarin:+.2f}%")
    r3.metric("YARIN %95 ÜST SINIR", f"{q95_yarin:+.2f}%")
    r4.metric("GÜNLÜK EWMA VOLATİLİTE", f"{guncel_vol:.2f}%")

    q05_hist = kantiller[:-1, 0]
    q50_hist = kantiller[:-1, 1]
    q95_hist = kantiller[:-1, 2]

    alt_ihlal           = np.mean(bt_ret < q05_hist) * 100.0
    ust_ihlal           = np.mean(bt_ret > q95_hist) * 100.0
    koridor_kapsama     = np.mean((bt_ret >= q05_hist) & (bt_ret <= q95_hist)) * 100.0
    ort_bant_genisligi = np.mean(q95_hist - q05_hist) * 100.0

    st.markdown("#### KANTİL KALİBRASYON VE İHLAL (EXCEEDANCE) TESTİ")
    tablo_risk = pd.DataFrame({
        "Kantil / Güven Bölgesi": [
            "%5 Alt Kuyruk İhlali (r < q05)",
            "%90 Güven Koridoru Kapsaması (q05 ≤ r ≤ q95)",
            "%95 Üst Kuyruk İhlali (r > q95)",
            "Ortalama Günlük Risk Koridoru Genişliği"
        ],
        "Teorik Hedef": ["%5.00", "%90.00", "%5.00", "Dinamik (Volatiliteye Duyarlı)"],
        "Model Gerçekleşen": [
            f"%{alt_ihlal:.2f}",
            f"%{koridor_kapsama:.2f}",
            f"%{ust_ihlal:.2f}",
            f"%{ort_bant_genisligi:.2f}"
        ],
        "Kalibrasyon Durumu": [
            "UYUMLU" if abs(alt_ihlal - 5.0) < 3.0 else "SAPMA VAR",
            "UYUMLU" if abs(koridor_kapsama - 90.0) < 5.0 else "SAPMA VAR",
            "UYUMLU" if abs(ust_ihlal - 5.0) < 3.0 else "SAPMA VAR",
            "AKTİF"
        ]
    })
    st.dataframe(tablo_risk, use_container_width=True, hide_index=True)

    pencere = min(risk_pencere_gun, len(bt_tarih))
    fig_risk = go.Figure()
    fig_risk.add_trace(go.Scatter(
        x=bt_tarih[-pencere:], y=q95_hist[-pencere:] * 100.0,
        mode="lines", name="%95 Üst Bant", line=dict(width=0), showlegend=False
    ))
    fig_risk.add_trace(go.Scatter(
        x=bt_tarih[-pencere:], y=q05_hist[-pencere:] * 100.0,
        mode="lines", name="%5 - %95 Güven Koridoru", fill="tonexty",
        fillcolor="rgba(99, 110, 250, 0.25)", line=dict(width=0)
    ))
    fig_risk.add_trace(go.Scatter(
        x=bt_tarih[-pencere:], y=q50_hist[-pencere:] * 100.0,
        mode="lines", name="Medyan Tahmin (%50)", line=dict(color="#FFA15A", width=1.2, dash="dot")
    ))
    fig_risk.add_trace(go.Scatter(
        x=bt_tarih[-pencere:], y=bt_ret[-pencere:] * 100.0,
        mode="markers+lines", name="Gerçekleşen Günlük Getiri (%)",
        line=dict(color="#EF553B", width=1.1), marker=dict(size=4)
    ))
    fig_risk.update_layout(
        title=f"Son {pencere} Gün: Gerçekleşen Getiri vs. %90 Kantil Güven Koridoru",
        template="plotly_dark", height=470, yaxis_title="Günlük Getiri (%)", hovermode="x unified"
    )
    st.plotly_chart(fig_risk, use_container_width=True)

# ==============================================================================
# TAB 4: ATTENTION XAI (AÇIKLANABİLİRLİK)
# ==============================================================================
with tab4:
    st.subheader("ZAMANSAL MODEL AÇIKLANABİLİRLİĞİ (TEMPORAL ATTENTION XAI)")

    with st.expander("📘 Derin Öğrenmede Açıklanabilir Yapay Zekâ (XAI) Nedir?", expanded=False):
        st.latex(r"\sum_{t=1}^{30} \alpha_t = 1, \qquad \text{Eşit Ağırlık Eşiği} = \frac{1}{30} \approx \%3.33")
        st.markdown("""
        * Standart tekrarlayan sinir ağları (RNN/LSTM) karar mekanizması açısından **kara kutu (black-box)** olarak bilinir.
        * **Temporal Attention** katmanı, modelin yarınki pozisyon kararını verirken son 30 işlem gününün her birine yüzde kaç odaklandığını açıkça ortaya koyar.
        * Eşit ağırlık çizgisi olan **%3.33** üzerindeki çubuklar, modelin özellikle rejim kırılması veya momentum sinyali tespit ettiği kritik günlerdir.
        """)
        st.info(
            "**Önemli Yorumlama Kuralı:** Dikkat ağırlığının yüksek çıkması o gün hissenin mutlaka yükseldiği "
            "anlamına gelmez; modelin yarınki yönü belirlerken en yüksek bilgi içeriğini (hacim şoku, volatilite "
            "sıçraması veya endeksten ayrışma) o tarihte bulduğunu gösterir."
        )

    son_dikkat    = attn_weights[-1] * 100.0
    son_30_idx    = tarihler[-seq_len:]
    son_30_tarih  = [t.strftime("%Y-%m-%d") for t in son_30_idx]
    en_onemli_idx = int(np.argmax(son_dikkat))

    x1, x2, x3, x4 = st.columns(4)
    x1.metric("YARINKİ KARAR", karar)
    x2.metric("EN KRİTİK REFERANS GÜN", son_30_tarih[en_onemli_idx])
    x3.metric("MAKSİMUM DİKKAT PAYI", f"%{son_dikkat[en_onemli_idx]:.2f}")
    x4.metric("UNİFORM EŞİK (1/30)", f"%{100.0 / seq_len:.2f}")

    son_30_fiyat = close_df["ASSET"].reindex(son_30_idx).values
    son_30_ret   = close_df["ASSET"].pct_change().reindex(son_30_idx).fillna(0.0).values * 100.0
    son_30_vol   = X_df["ewma_cond_vol"].reindex(son_30_idx).values * 100.0
    sirali_idx   = np.argsort(son_dikkat)[::-1][:top_xai_gun]

    st.markdown(f"#### KARARA EN ÇOK ETKİ EDEN İLK {top_xai_gun} GÜN VE PİYASA KOŞULLARI")
    tablo_xai = pd.DataFrame({
        "Sıra": range(1, top_xai_gun + 1),
        "Referans Tarihi": [son_30_tarih[i] for i in sirali_idx],
        "Dikkat Ağırlığı (%)": [round(float(son_dikkat[i]), 2) for i in sirali_idx],
        "Uniform Eşik Katı": [f"{son_dikkat[i] / (100.0 / seq_len):.2f}x" for i in sirali_idx],
        "O Günkü Kapanış (TL)": [round(float(son_30_fiyat[i]), 2) for i in sirali_idx],
        "O Günkü Getiri (%)": [round(float(son_30_ret[i]), 2) for i in sirali_idx],
        "EWMA Volatilite (%)": [round(float(son_30_vol[i]), 2) for i in sirali_idx],
    })
    st.dataframe(tablo_xai, use_container_width=True, hide_index=True)

    renkler = ["#00CC96" if w > (100.0 / seq_len) else "#636EFA" for w in son_dikkat]
    fig_xai = go.Figure(go.Bar(
        x=son_30_tarih, y=son_dikkat,
        marker_color=renkler, name="Dikkat Ağırlığı (%)"
    ))
    fig_xai.add_hline(
        y=100.0 / seq_len, line_dash="dash", line_color="#FFA15A",
        annotation_text=f"Eşit Ağırlık Eşiği (%{100.0 / seq_len:.2f})",
        annotation_position="top left"
    )
    fig_xai.update_layout(
        title="Temporal Attention Dağılımı: Son 30 İşlem Gününün Karara Etkisi (%)",
        template="plotly_dark", height=440,
        xaxis_title="İşlem Günü", yaxis_title="Dikkat Ağırlığı (%)"
    )
    st.plotly_chart(fig_xai, use_container_width=True)
