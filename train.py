import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import yfinance as yf

from model import QuantAttentionLSTM, QuantilesRiskNet


# --- 1. ÖZELLİK MÜHENDİSLİĞİ (app.py İLE BİREBİR AYNI) ---
def özellikler(close_df: pd.DataFrame, vol_series: pd.Series, egitim_mi: bool = True):
    df = pd.DataFrame(index=close_df.index)

    asset = close_df["ASSET"]
    bist  = close_df["BIST"]
    usd   = close_df["USD"]
    brent = close_df["BRENT"]

    ret_1d  = asset.pct_change()
    log_ret = np.log(asset / asset.shift(1))

    df["ret_1d"]  = ret_1d
    df["ret_5d"]  = asset.pct_change(5)
    df["ret_20d"] = asset.pct_change(20)

    # Koşullu oynaklık ve rejim değişimi
    df["ewma_cond_vol"]  = log_ret.ewm(span=20, adjust=False).std()
    df["vol_5d"]         = log_ret.rolling(5).std()
    df["vol_ratio_5_20"] = df["vol_5d"] / (df["ewma_cond_vol"] + 1e-8)

    # Trend sapmaları
    df["dist_sma20"] = (asset / asset.rolling(20).mean()) - 1.0
    df["dist_sma50"] = (asset / asset.rolling(50).mean()) - 1.0

    # Normalize RSI
    delta = asset.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs    = gain / (loss + 1e-8)
    rsi   = 100.0 - (100.0 / (1.0 + rs))
    df["rsi_norm"] = (rsi - 50.0) / 50.0

    # Hacim şoku
    log_vol = np.log1p(vol_series.clip(lower=0))
    df["vol_anomali"] = log_vol - log_vol.rolling(20).mean()

    # Makro ve göreli güç
    df["bist_ret"]        = bist.pct_change()
    df["usd_ret"]         = usd.pct_change()
    df["brent_ret"]       = brent.pct_change()
    df["rel_strength"]    = ret_1d - df["bist_ret"]
    df["rolling_beta_60"] = ret_1d.rolling(60).cov(df["bist_ret"]) / (df["bist_ret"].rolling(60).var() + 1e-8)

    if egitim_mi:
        df["y_raw"] = asset.pct_change().shift(-1)

        # Yalnızca gerçek ayı/düzeltme bacaklarında (-%2 altı 10 günlük getiri) nakde kaç, geri kalanında malda kal
        fwd_10d_ret = (asset.shift(-10) / asset) - 1.0
        df["y_bin"] = np.where(fwd_10d_ret > -0.02, 1.0, 0.0)

        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        X_df = df.drop(columns=["y_raw", "y_bin"])
        return X_df, (df["y_raw"].values, df["y_bin"].values), X_df.index

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df, None, df.index


# --- 2. KAYAN PENCERE DATASETİ ---
class QuantWindowDataset(Dataset):
    def __init__(self, X_scaled: np.ndarray, y_raw: np.ndarray, y_bin: np.ndarray, seq_len: int = 30):
        self.X = torch.tensor(X_scaled, dtype=torch.float32)
        self.y_raw = torch.tensor(y_raw, dtype=torch.float32)
        self.y_bin = torch.tensor(y_bin, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.X) - self.seq_len + 1)

    def __getitem__(self, idx):
        end = idx + self.seq_len
        return self.X[idx:end], self.y_raw[end - 1], self.y_bin[end - 1]


# --- 3. ÇOKLU HİSSE VERİ HAZIRLIĞI ---
def coklu_hisse_hazirla(hisse_listesi, baslangic="2016-01-01", seq_len=30, train_orani=0.80):
    makro_semboller = {"XU100.IS": "BIST", "TRY=X": "USD", "BZ=F": "BRENT"}
    tum_semboller = list(set(hisse_listesi + list(makro_semboller.keys())))

    print(f"Veriler indiriliyor ({len(hisse_listesi)} hisse + 3 makro gösterge)...")
    raw = yf.download(tum_semboller, start=baslangic, progress=False)
    close_all = raw["Close"]
    vol_all   = raw["Volume"]

    train_ham, val_ham = [], []

    for hisse in hisse_listesi:
        if hisse not in close_all.columns:
            continue

        sub_close = pd.DataFrame({
            "ASSET": close_all[hisse],
            "BIST":  close_all["XU100.IS"],
            "USD":   close_all["TRY=X"],
            "BRENT": close_all["BZ=F"],
        }).ffill().dropna()

        sub_vol = vol_all[hisse].reindex(sub_close.index).ffill().fillna(0.0)
        X_df, (y_raw, y_bin), _ = özellikler(sub_close, sub_vol, egitim_mi=True)

        if len(X_df) < seq_len + 50:
            continue

        split = int(len(X_df) * train_orani)
        train_ham.append((X_df.values[:split], y_raw[:split], y_bin[:split]))
        val_ham.append((X_df.values[split:], y_raw[split:], y_bin[split:]))
        print(f"  ✓ {hisse:<10} | Eğitim: {split} gün (Trend İçi Gün: %{y_bin[:split].mean()*100:.1f})")

    X_train_all = np.vstack([item[0] for item in train_ham])
    scaler_mean = np.mean(X_train_all, axis=0).astype(np.float32)
    scaler_std  = (np.std(X_train_all, axis=0) + 1e-8).astype(np.float32)

    train_ds, val_ds = [], []
    for X_tr, yr_tr, yb_tr in train_ham:
        X_sc = np.clip((X_tr - scaler_mean) / scaler_std, -5.0, 5.0)
        train_ds.append(QuantWindowDataset(X_sc, yr_tr, yb_tr, seq_len=seq_len))

    for X_va, yr_va, yb_va in val_ham:
        X_sc = np.clip((X_va - scaler_mean) / scaler_std, -5.0, 5.0)
        val_ds.append(QuantWindowDataset(X_sc, yr_va, yb_va, seq_len=seq_len))

    return ConcatDataset(train_ds), ConcatDataset(val_ds), scaler_mean, scaler_std, X_train_all.shape[1]


# --- 4. TREND KORUMA + BİLEŞİK GETİRİ EĞİTİM DÖNGÜSÜ ---
def egit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Aktif Eğitim Donanımı: {device}")

    bist_havuzu = [
        "FROTO.IS", "THYAO.IS", "ASELS.IS", "KCHOL.IS", "AKBNK.IS",
        "TUPRS.IS", "BIMAS.IS", "EREGL.IS", "SISE.IS",  "SAHOL.IS"
    ]
    seq_len = 30
    epochs  = 40
    batch_size = 128

    train_ds, val_ds, scaler_mean, scaler_std, n_features = coklu_hisse_hazirla(
        bist_havuzu, baslangic="2016-01-01", seq_len=seq_len
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    sinyal_model = QuantAttentionLSTM(n_features=n_features, hidden_dim=64).to(device)
    risk_model   = QuantilesRiskNet(n_features=n_features, hidden_dim=64).to(device)

    opt_sinyal = torch.optim.AdamW(sinyal_model.parameters(), lr=1e-3, weight_decay=1e-3)
    opt_risk   = torch.optim.AdamW(risk_model.parameters(), lr=1e-3, weight_decay=1e-4)

    taus = torch.tensor([0.05, 0.50, 0.95], device=device).view(1, 3)
    best_val_s, best_val_r = float("inf"), float("inf")
    best_s_sd, best_r_sd   = None, None

    for epoch in range(1, epochs + 1):
        sinyal_model.train()
        risk_model.train()

        for bx, by_raw, by_bin in train_loader:
            bx, by_raw, by_bin = bx.to(device), by_raw.to(device), by_bin.to(device)

            # 1) Ayı Rejimi Filtresi (BCE) + Bileşik Getiri Maksimizasyonu
            opt_sinyal.zero_grad()
            poz, _ = sinyal_model(bx)
            poz = poz.squeeze(-1)

            prob     = torch.clamp((poz + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
            bce_loss = F.binary_cross_entropy(prob, by_bin)

            spot_alloc    = torch.sigmoid(poz * 5.0)
            pnl           = spot_alloc * by_raw - 0.0005 * spot_alloc
            wealth_reward = 30.0 * torch.mean(pnl)
            downside_pen  = 15.0 * torch.sqrt(torch.mean(torch.clamp(pnl, max=0.0) ** 2) + 1e-6)

            loss_s = bce_loss - wealth_reward + downside_pen
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(sinyal_model.parameters(), 1.0)
            opt_sinyal.step()

            # 2) Multi-Quantile Pinball Loss
            opt_risk.zero_grad()
            q_pred = risk_model(bx)
            hata   = by_raw.unsqueeze(1) - q_pred
            loss_r = torch.mean(torch.maximum((taus - 1.0) * hata, taus * hata))
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(risk_model.parameters(), 1.0)
            opt_risk.step()

        # Validation
        sinyal_model.eval()
        risk_model.eval()
        va_s, va_r = 0.0, 0.0
        val_poz_list = []

        with torch.no_grad():
            for bx, by_raw, by_bin in val_loader:
                bx, by_raw, by_bin = bx.to(device), by_raw.to(device), by_bin.to(device)

                poz, _ = sinyal_model(bx)
                poz = poz.squeeze(-1)
                val_poz_list.append(poz.cpu())

                prob          = torch.clamp((poz + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
                bce_loss      = F.binary_cross_entropy(prob, by_bin)
                spot_alloc    = torch.sigmoid(poz * 5.0)
                pnl           = spot_alloc * by_raw - 0.0005 * spot_alloc
                wealth_reward = 30.0 * torch.mean(pnl)
                downside_pen  = 15.0 * torch.sqrt(torch.mean(torch.clamp(pnl, max=0.0) ** 2) + 1e-6)
                loss_s        = bce_loss - wealth_reward + downside_pen

                q_pred = risk_model(bx)
                hata   = by_raw.unsqueeze(1) - q_pred
                loss_r = torch.mean(torch.maximum((taus - 1.0) * hata, taus * hata))

                va_s += loss_s.item()
                va_r += loss_r.item()

        va_s /= len(val_loader)
        va_r /= len(val_loader)
        tum_val_poz = torch.cat(val_poz_list)

        if va_s < best_val_s:
            best_val_s = va_s
            best_s_sd  = {k: v.cpu().clone() for k, v in sinyal_model.state_dict().items()}

        if va_r < best_val_r:
            best_val_r = va_r
            best_r_sd  = {k: v.cpu().clone() for k, v in risk_model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            long_oran = (tum_val_poz > 0.0).float().mean().item() * 100.0
            print(
                f"Epoch {epoch:02d}/{epochs} | Val Loss: {va_s:+.4f} | "
                f"Ort. Skor: {tum_val_poz.mean().item():+.2f} | "
                f"Boğa Gün: %{long_oran:.1f}"
            )

    torch.save({
        "sinyal_state_dict": best_s_sd,
        "risk_state_dict":   best_r_sd,
        "scaler_mean":       scaler_mean,
        "scaler_std":        scaler_std,
        "n_features":        n_features,
        "seq_len":           seq_len,
        "egitim_hisseleri":  bist_havuzu,
    }, "quant_model_paketi.pth")
    print("\n✅ Trend korumalı ve bileşik getiri odaklı model kaydedildi!")


if __name__ == "__main__":
    egit()