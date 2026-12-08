import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- TAB 1 & TAB 2: 

def agirlik_ilkle(modul):
    if isinstance(modul, nn.Linear):
        nn.init.xavier_uniform_(modul.weight)
        if modul.bias is not None:
            nn.init.zeros_(modul.bias)
    elif isinstance(modul, (nn.LSTM, nn.GRU)):
        for isim, param in modul.named_parameters():
            if "weight_ih" in isim:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in isim:
                nn.init.orthogonal_(param)
            elif "bias" in isim:
                nn.init.zeros_(param)


class TorchStandardScaler:
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.std = None
        self.mean = None

    def fit(self, X_train):
        self.std  = X_train.std(dim=0, unbiased=False, keepdim=True) + self.eps
        self.mean = X_train.mean(dim=0, keepdim=True)
        return self

    def transform(self, X):
        return torch.clamp((X - self.mean) / self.std, min=-5.0, max=5.0)

    def fit_transform(self, X_train):
        return self.fit(X_train).transform(X_train)


class QuantWindowDataset(Dataset):
    def __init__(self, X_tensor, y_tensor, seq_len=30):
        self.X = X_tensor
        self.y = y_tensor
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.X) - self.seq_len + 1)

    def __getitem__(self, idx):
        x_seq  = self.X[idx : idx + self.seq_len]
        y_next = self.y[idx + self.seq_len - 1].unsqueeze(0)
        return x_seq, y_next


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out):
        scores = self.scorer(lstm_out)
        weights = F.softmax(scores, dim=1)
        context = torch.sum(weights * lstm_out, dim=1)
        return context, weights.squeeze(-1)


class QuantAttentionLSTM(nn.Module):
    def __init__(self, n_features, hidden_dim=64, num_layers=2, dropout=0.25):
        super().__init__()
        self.input_norm = nn.LayerNorm(n_features)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.post_norm = nn.LayerNorm(hidden_dim)
        self.attention = TemporalAttention(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.input_norm(x)
        lstm_out, _ = self.lstm(x)
        lstm_out = self.post_norm(lstm_out)
        context, attn_weights = self.attention(lstm_out)
        position = self.head(context)
        return position, attn_weights


# --- TAB 3: RİSK 

class MultiQuantilePaintballLoss(nn.Module):
    def __init__(self, quantiles=(0.05, 0.50, 0.95)):
        super().__init__()
        self.register_buffer("q", torch.tensor(quantiles, dtype=torch.float32).view(1, -1))

    def forward(self, preds, target):
        errors = target - preds
        return torch.maximum((self.q - 1.0) * errors, self.q * errors).mean()


class QuantilesRiskNet(nn.Module):
    def __init__(self, n_features, hidden_dim=64, n_quantiles=3):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, n_quantiles)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])

        