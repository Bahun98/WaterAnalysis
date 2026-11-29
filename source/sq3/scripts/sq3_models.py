"""The shortlisted techniques and their (small) tuning grids.

All trained models take the same input matrix: the 3 structure columns first, then the monthly time series (7 months x 17
bands/indices, month by month) or, for the "candidate pool" variants, the 102 SQ2 summary features. Every model accepts
sample weights, so every model sees the same training rows and the same class balance.

  logistic   ridge-penalised logistic regression (the simple, interpretable reference)
  rf         Random Forest (Breiman, 2001), 200 trees
  gb         histogram-based gradient boosting (sklearn HistGradientBoostingClassifier, inspired by LightGBM, Ke et al., 2017)
  tempcnn    a small temporal convolutional network on the monthly series (after Pelletier et al., 2019): two 1-D convolutions
             along the time axis, the structure columns joined before the dense layers, a mask channel for missing months
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_STRUCT, N_MONTHS, N_CHANNELS = 3, 7, 17


class Logistic:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y, w):
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.m.fit(X, y, logisticregression__sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class RandomForest:
    def __init__(self, max_features="sqrt", min_samples_leaf=5, n_estimators=200, seed=0):
        self.kw = dict(max_features=max_features, min_samples_leaf=min_samples_leaf, n_estimators=n_estimators, random_state=seed, n_jobs=1)

    def fit(self, X, y, w):
        self.m = RandomForestClassifier(**self.kw).fit(X, y, sample_weight=w)    # sklearn >= 1.4 handles missing values natively
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class GradientBoosting:
    def __init__(self, max_depth=3, max_iter=100, learning_rate=0.05, seed=0):
        self.kw = dict(max_depth=max_depth, max_iter=max_iter, learning_rate=learning_rate, min_samples_leaf=40,
                       l2_regularization=1.0, early_stopping=False, random_state=seed)

    def fit(self, X, y, w):
        self.m = HistGradientBoostingClassifier(**self.kw).fit(X, y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


class TempCNN:
    """Two temporal convolutions over the 7 monthly steps, then dense layers. Trained with the weighted binary cross-entropy;
    the prediction is the mean of `n_seeds` networks that differ only in their random start."""

    def __init__(self, filters=32, dropout=0.3, epochs=30, lr=2e-3, weight_decay=1e-3, batch=256, n_seeds=1):
        self.p = dict(filters=filters, dropout=dropout, epochs=epochs, lr=lr, weight_decay=weight_decay, batch=batch)
        self.n_seeds = n_seeds

    # -- input handling: standardise with training statistics, missing months become 0 plus a mask channel
    def _prep(self, X):
        import torch
        S = (X[:, :N_STRUCT] - self.s_mu) / self.s_sd
        seq = X[:, N_STRUCT:].reshape(len(X), N_MONTHS, N_CHANNELS)
        miss = np.isnan(seq).any(axis=2)
        seq = np.where(np.isnan(seq), 0.0, (seq - self.c_mu) / self.c_sd)
        seq = np.concatenate([seq, miss[:, :, None].astype(float)], axis=2).transpose(0, 2, 1)   # n x 18 x 7
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(S, dtype=torch.float32)

    def _net(self, seed):
        import torch
        from torch import nn
        torch.manual_seed(seed)
        f, d = self.p["filters"], self.p["dropout"]

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.conv = nn.Sequential(nn.Conv1d(N_CHANNELS + 1, f, 3, padding=1), nn.BatchNorm1d(f), nn.ReLU(), nn.Dropout(d),
                                       nn.Conv1d(f, f, 3, padding=1), nn.BatchNorm1d(f), nn.ReLU(), nn.Dropout(d))
                s.head = nn.Sequential(nn.Linear(f * N_MONTHS + N_STRUCT, 64), nn.ReLU(), nn.Dropout(d), nn.Linear(64, 1))

            def forward(s, seq, st):
                return s.head(torch.cat([s.conv(seq).flatten(1), st], dim=1)).squeeze(1)
        return Net()

    def fit(self, X, y, w):
        import torch
        torch.set_num_threads(1)
        self.s_mu, self.s_sd = X[:, :N_STRUCT].mean(0), X[:, :N_STRUCT].std(0) + 1e-9
        seq = X[:, N_STRUCT:].reshape(len(X), N_MONTHS, N_CHANNELS).reshape(-1, N_CHANNELS)
        self.c_mu, self.c_sd = np.nanmean(seq, 0), np.nanstd(seq, 0) + 1e-9
        seq_t, s_t = self._prep(X)
        y_t, w_t = torch.tensor(y, dtype=torch.float32), torch.tensor(w / w.mean(), dtype=torch.float32)
        self.nets = []
        for seed in range(self.n_seeds):
            net = self._net(seed)
            opt = torch.optim.Adam(net.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
            g = torch.Generator().manual_seed(seed)
            for _ in range(self.p["epochs"]):
                net.train()
                perm = torch.randperm(len(y_t), generator=g)
                for i in range(0, len(perm), self.p["batch"]):
                    b = perm[i:i + self.p["batch"]]
                    if len(b) < 2:
                        continue
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(seq_t[b], s_t[b]), y_t[b], reduction="none") * w_t[b]).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            net.eval()
            self.nets.append(net)
        return self

    def predict(self, X):
        import torch
        seq_t, s_t = self._prep(X)
        with torch.no_grad():
            return np.mean([torch.sigmoid(n(seq_t, s_t)).numpy() for n in self.nets], axis=0)


# ---------------------------------------------------------------- the grids (first entry = simplest, wins ties)
GRIDS = {
    "logistic": [dict(C=c) for c in (0.1, 1.0, 10.0)],
    "rf": [dict(max_features=mf, min_samples_leaf=ml) for mf in ("sqrt", 0.3) for ml in (3, 10)],
    "gb": [dict(max_depth=d, max_iter=i) for d in (3, 6) for i in (100, 200)],
    "tempcnn": [dict(filters=f, dropout=d) for f, d in ((16, 0.3), (32, 0.3), (32, 0.5), (64, 0.5))],
}
FACTORY = {"logistic": Logistic, "rf": RandomForest, "gb": GradientBoosting, "tempcnn": TempCNN}
