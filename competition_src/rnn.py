
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TimeSeriesDataset(Dataset):
    """Sliding-window dataset that groups rows by series and sorts by time."""

    def __init__(self, X, y, w, series_ids, ts_indices, seq_len=20, min_target_ts=None):
        self.seq_len = seq_len
        self.samples = []  # list of (X_window, y_target, w_target)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        w = np.asarray(w, dtype=np.float32)
        series_ids = np.asarray(series_ids)
        ts_indices = np.asarray(ts_indices)

        n_features = X.shape[1]

        unique_series = np.unique(series_ids)
        for sid in unique_series:
            mask = series_ids == sid
            idx = np.where(mask)[0]
            # sort by ts_index within series
            order = np.argsort(ts_indices[idx])
            idx = idx[order]

            X_s = X[idx]
            y_s = y[idx]
            w_s = w[idx]
            ts_s = ts_indices[idx]

            n = len(idx)
            if n == 0:
                continue

            if n < seq_len:
                # left-pad with zeros
                pad_len = seq_len - n
                X_pad = np.zeros((pad_len, n_features), dtype=np.float32)
                X_win = np.vstack([X_pad, X_s])
                if min_target_ts is None or ts_s[-1] >= min_target_ts:
                    self.samples.append((X_win, y_s[-1], w_s[-1]))
            else:
                # sliding windows
                for i in range(seq_len, n + 1):
                    if min_target_ts is not None and ts_s[i - 1] < min_target_ts:
                        continue
                    X_win = X_s[i - seq_len:i]
                    self.samples.append((X_win, y_s[i - 1], w_s[i - 1]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        X_win, y_t, w_t = self.samples[idx]
        return (
            torch.from_numpy(X_win),
            torch.tensor(y_t, dtype=torch.float32),
            torch.tensor(w_t, dtype=torch.float32),
        )


class PredictDataset(Dataset):
    """Dataset for prediction: creates one window per row using available history."""

    def __init__(self, X_hist, ts_hist, series_hist, X_pred, ts_pred, series_pred, seq_len=20):
        self.seq_len = seq_len
        self.windows = []

        X_hist = np.asarray(X_hist, dtype=np.float32)
        ts_hist = np.asarray(ts_hist)
        series_hist = np.asarray(series_hist)
        X_pred = np.asarray(X_pred, dtype=np.float32)
        ts_pred = np.asarray(ts_pred)
        series_pred = np.asarray(series_pred)

        n_features = X_pred.shape[1]

        # Build history lookup per series
        hist_by_series = {}
        unique_s = np.unique(series_hist)
        for sid in unique_s:
            mask = series_hist == sid
            idx = np.where(mask)[0]
            order = np.argsort(ts_hist[idx])
            idx = idx[order]
            hist_by_series[sid] = (X_hist[idx], ts_hist[idx])

        # Build windows for prediction rows
        for i in range(len(X_pred)):
            sid = series_pred[i]
            ts_i = ts_pred[i]
            row = X_pred[i:i + 1]

            if sid in hist_by_series:
                X_h, ts_h = hist_by_series[sid]
                # Use history rows with ts < ts_i, plus the current row
                before_mask = ts_h < ts_i
                X_before = X_h[before_mask]
                combined = np.vstack([X_before, row]) if len(X_before) > 0 else row
            else:
                combined = row

            n = len(combined)
            if n >= seq_len:
                window = combined[n - seq_len:n]
            else:
                pad_len = seq_len - n
                pad = np.zeros((pad_len, n_features), dtype=np.float32)
                window = np.vstack([pad, combined])

            self.windows.append(window)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return torch.from_numpy(self.windows[idx])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2,
                 dropout=0.3, rnn_type="LSTM"):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)

        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, 1)

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = self.norm(x)
        out, _ = self.rnn(x)
        # Take last timestep
        last = out[:, -1, :]
        h = self.drop1(last)
        h = self.fc1(h)
        h = self.relu(h)
        h = self.drop2(h)
        return self.fc2(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Sklearn-compatible wrapper
# ---------------------------------------------------------------------------

class RNNRegressorWrapper:
    """Sklearn-compatible wrapper for RNN training and prediction."""

    def __init__(self, rnn_type="LSTM", hidden_size=128, num_layers=2,
                 dropout=0.3, seq_len=20, lr=1e-3, batch_size=512,
                 epochs=50, patience=5, weight_decay=1e-4, top_k_features=10):
        self.rnn_type = rnn_type
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.seq_len = seq_len
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.weight_decay = weight_decay
        self.top_k_features = top_k_features

        self.model_ = None
        self.device_ = None
        self._selected_features = None  # indices of top-k features

        # Series info set externally before fit/predict
        self._train_series = None
        self._train_ts = None
        self._val_series = None
        self._val_ts = None
        self._pred_series = None
        self._pred_ts = None
        # History for prediction context
        self._hist_X = None
        self._hist_ts = None
        self._hist_series = None

    def set_series_info(self, series_ids, ts_indices, split="train"):
        """Store series/time info for the upcoming fit or predict call."""
        if split == "train":
            self._train_series = np.asarray(series_ids)
            self._train_ts = np.asarray(ts_indices)
        elif split == "val":
            self._val_series = np.asarray(series_ids)
            self._val_ts = np.asarray(ts_indices)
        elif split == "predict":
            self._pred_series = np.asarray(series_ids)
            self._pred_ts = np.asarray(ts_indices)

    def set_history(self, X, ts_indices, series_ids):
        """Set history context for prediction (rows before the prediction set)."""
        self._hist_X = np.asarray(X, dtype=np.float32)
        self._hist_ts = np.asarray(ts_indices)
        self._hist_series = np.asarray(series_ids)

    def _select_features(self, X, y, w):
        """Select top-k features by weighted absolute correlation with target."""
        k = self.top_k_features
        if k is None or k >= X.shape[1]:
            self._selected_features = np.arange(X.shape[1])
            return X

        correlations = np.zeros(X.shape[1])
        w_sum = w.sum()
        if w_sum > 0:
            y_mean = np.average(y, weights=w)
            y_c = y - y_mean
            y_std = np.sqrt(np.sum(w * y_c ** 2) / w_sum)
            if y_std > 1e-12:
                for j in range(X.shape[1]):
                    col = X[:, j]
                    col_mean = np.average(col, weights=w)
                    col_c = col - col_mean
                    col_std = np.sqrt(np.sum(w * col_c ** 2) / w_sum)
                    if col_std > 1e-12:
                        cov = np.sum(w * col_c * y_c) / w_sum
                        correlations[j] = abs(cov / (col_std * y_std))

        top_idx = np.argsort(correlations)[-k:]
        self._selected_features = np.sort(top_idx)
        return X[:, self._selected_features]

    def _apply_feature_selection(self, X):
        """Apply saved feature selection to new data."""
        if self._selected_features is not None:
            return X[:, self._selected_features]
        return X

    def fit(self, X, y, sample_weight=None,
            X_val=None, y_val=None, w_val=None,
            val_series=None, val_ts=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        w = np.asarray(sample_weight, dtype=np.float32) if sample_weight is not None else np.ones(len(y), dtype=np.float32)

        # Select top-k features
        X = self._select_features(X, y, w)
        if X_val is not None:
            X_val = self._apply_feature_selection(np.asarray(X_val, dtype=np.float32))

        series = self._train_series
        ts = self._train_ts
        if series is None or ts is None:
            raise ValueError("Must call set_series_info(split='train') before fit")

        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_features = X.shape[1]

        self.model_ = RNNModel(
            input_size=n_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            rnn_type=self.rnn_type,
        ).to(self.device_)

        train_ds = TimeSeriesDataset(X, y, w, series, ts, self.seq_len)
        print(f"    {self.rnn_type}: device={self.device_}, samples={len(train_ds)}, "
              f"features={n_features}/{self.top_k_features}sel, seq_len={self.seq_len}, epochs={self.epochs}")
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                  num_workers=0, pin_memory=self.device_.type == "cuda")

        # Validation dataset
        val_loader = None
        if X_val is not None and y_val is not None:
            v_series = val_series if val_series is not None else self._val_series
            v_ts = val_ts if val_ts is not None else self._val_ts
            w_v = np.asarray(w_val, dtype=np.float32) if w_val is not None else np.ones(len(y_val), dtype=np.float32)
            if v_series is not None and v_ts is not None:
                # Build val dataset with train history for context,
                # but only emit windows whose target is a val row
                all_X = np.vstack([X, np.asarray(X_val, dtype=np.float32)])
                all_y = np.concatenate([y, np.asarray(y_val, dtype=np.float32)])
                all_w = np.concatenate([w, w_v])
                all_series = np.concatenate([series, v_series])
                all_ts = np.concatenate([ts, v_ts])
                val_min_ts = int(v_ts.min())
                val_ds = TimeSeriesDataset(all_X, all_y, all_w, all_series, all_ts,
                                           self.seq_len, min_target_ts=val_min_ts)
                val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False,
                                        num_workers=0, pin_memory=self.device_.type == "cuda")

        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr,
                                       weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2)

        use_amp = self.device_.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        self.model_.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            n_batches = 0
            for X_b, y_b, w_b in train_loader:
                X_b = X_b.to(self.device_)
                y_b = y_b.to(self.device_)
                w_b = w_b.to(self.device_)

                optimizer.zero_grad()
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        pred = self.model_(X_b)
                        loss = (w_b * (y_b - pred) ** 2).mean()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    pred = self.model_(X_b)
                    loss = (w_b * (y_b - pred) ** 2).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                    optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = total_loss / max(n_batches, 1)

            # Early stopping on validation
            if val_loader is not None:
                val_loss = self._eval_loss(val_loader)
                marker = ""
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model_.state_dict().items()}
                    marker = " *"
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        print(f"      epoch {epoch+1}/{self.epochs}: train={avg_loss:.4f} val={val_loss:.4f} (early stop)")
                        break
                print(f"      epoch {epoch+1}/{self.epochs}: train={avg_loss:.4f} val={val_loss:.4f}{marker}")
            else:
                print(f"      epoch {epoch+1}/{self.epochs}: train={avg_loss:.4f}")

        if best_state is not None:
            self.model_.load_state_dict(best_state)

        return self

    def _eval_loss(self, loader):
        self.model_.eval()
        total = 0.0
        n = 0
        with torch.no_grad():
            for X_b, y_b, w_b in loader:
                X_b = X_b.to(self.device_)
                y_b = y_b.to(self.device_)
                w_b = w_b.to(self.device_)
                pred = self.model_(X_b)
                loss = (w_b * (y_b - pred) ** 2).sum().item()
                total += loss
                n += w_b.sum().item()
        self.model_.train()
        return total / max(n, 1e-8)

    def predict(self, X):
        if self.model_ is None:
            return np.zeros(len(X))

        self.model_.eval()
        X = self._apply_feature_selection(np.asarray(X, dtype=np.float32))

        pred_series = self._pred_series
        pred_ts = self._pred_ts
        if pred_series is None or pred_ts is None:
            raise ValueError("Must call set_series_info(split='predict') before predict")

        hist_X = self._hist_X
        hist_ts = self._hist_ts
        hist_series = self._hist_series

        if hist_X is None:
            # No history - use empty
            hist_X = np.empty((0, X.shape[1]), dtype=np.float32)
            hist_ts = np.array([], dtype=np.int64)
            hist_series = np.array([], dtype=pred_series.dtype)
        else:
            hist_X = self._apply_feature_selection(hist_X)

        ds = PredictDataset(hist_X, hist_ts, hist_series,
                            X, pred_ts, pred_series, self.seq_len)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False,
                            num_workers=0, pin_memory=self.device_.type == "cuda")

        preds = []
        with torch.no_grad():
            for X_b in loader:
                X_b = X_b.to(self.device_)
                out = self.model_(X_b)
                preds.append(out.cpu().numpy())

        self.model_.train()
        return np.concatenate(preds)


def encode_series(df):
    """Encode (sub_code, horizon) pairs as integer IDs."""
    keys = df["sub_code"].astype(str) + "_" + df["horizon"].astype(str)
    categories = keys.unique()
    mapping = {k: i for i, k in enumerate(categories)}
    return keys.map(mapping).values
