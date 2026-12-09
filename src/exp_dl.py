"""Deep-learning baselines with the same information set and the same rolling-origin protocol as exp_main.

Learners (quantile outputs at the 19 levels of exp_main, pinball loss, target log PM2.5 of D+h)
  cnnbilstm  Conv1d -> BiLSTM -> additive attention over a 14-day window of daily inputs, concatenated with the
             target-day covariates; the CNN-BiLSTM-attention family used for Delhi PM2.5 in the literature
  tide       dense encoder-decoder with residual blocks over the flattened window and covariates, after
             TiDE (Das et al. 2023), with a linear skip from the last observed log PM2.5
Each model is trained with Adam, early stopping on the last 15 % of the training period (chronological),
two seeds averaged. Output files follow exp_main: results/main/raw_<learner>_h<h>.parquet.

Usage: python -I src/exp_dl.py <fire 0|1>
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_main import NWP_START, TAUS, YEARS  # noqa: E402
from experiment import assemble, load_fires, load_nwp_fut  # noqa: E402

L = 14
SEEDS = (0, 1)
LOGCOLS = ("pm25", "pm10", "no2", "co", "so2", "nh3", "no", "o3", "logfires", "logfrp")


def split_columns(X):
    seq = [c for c in X.columns if c.endswith("_l0") or c.startswith("logfires_sum")]
    fut = [c for c in X.columns if c.startswith("f_")]
    return seq, fut


def prep(X, seq_cols, fut_cols, stats=None):
    S = X[seq_cols].copy()
    for c in seq_cols:
        if any(c.startswith(k) for k in ("pm25", "pm10", "no2", "co_", "so2", "nh3", "no_", "o3")):
            S[c] = np.log1p(S[c].clip(lower=0))
    S["pm25_missing"] = X["pm25_l0"].isna().astype(float)
    F = X[fut_cols].copy()
    if stats is None:
        stats = (S.mean(), S.std().replace(0, 1).fillna(1), F.mean(), F.std().replace(0, 1).fillna(1))
    S = ((S - stats[0]) / stats[1]).fillna(0.0)
    F = ((F - stats[2]) / stats[3]).fillna(0.0)
    arr = S.to_numpy(dtype=np.float32)
    win = np.stack([np.roll(arr, k, axis=0) for k in range(L - 1, -1, -1)], axis=1)
    win[:L - 1] = 0.0
    return win, F.to_numpy(dtype=np.float32), stats


class CNNBiLSTMAtt(nn.Module):
    def __init__(self, fs, ff, K, hid=32):
        super().__init__()
        self.conv = nn.Conv1d(fs, hid, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(hid, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1)
        self.head = nn.Sequential(nn.Linear(2 * hid + ff, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, K))

    def forward(self, xs, xf, last):
        h = torch.relu(self.conv(xs.transpose(1, 2))).transpose(1, 2)
        o, _ = self.lstm(h)
        w = torch.softmax(self.att(o).squeeze(-1), dim=1)
        c = (w.unsqueeze(-1) * o).sum(1)
        return self.head(torch.cat([c, xf], 1)) + last


class ResBlock(nn.Module):
    def __init__(self, din, dout, hid, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(din, hid), nn.ReLU(), nn.Linear(hid, dout), nn.Dropout(p))
        self.skip = nn.Linear(din, dout)
        self.norm = nn.LayerNorm(dout)

    def forward(self, x):
        return self.norm(self.f(x) + self.skip(x))


class TiDE(nn.Module):
    def __init__(self, fs, ff, K, hid=128):
        super().__init__()
        self.enc = nn.Sequential(ResBlock(fs * L + ff, hid, hid), ResBlock(hid, hid, hid))
        self.dec = nn.Sequential(ResBlock(hid, hid, hid), nn.Linear(hid, K))

    def forward(self, xs, xf, last):
        z = self.enc(torch.cat([xs.flatten(1), xf], 1))
        return self.dec(z) + last


def pinball(pred, y, taus):
    u = y[:, None] - pred
    return torch.mean(torch.maximum(taus * u, (taus - 1) * u))


def train_predict(kind, Ws, Fs, last, z, tests, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(z)
    cut = int(n * 0.85)
    taus = torch.tensor(TAUS, dtype=torch.float32)[None, :]
    model = (CNNBiLSTMAtt if kind == "cnnbilstm" else TiDE)(Ws.shape[2], Fs.shape[1], len(TAUS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    t = [torch.tensor(a) for a in (Ws, Fs, last[:, None], z)]
    best, best_state, bad = np.inf, None, 0
    for epoch in range(200):
        model.train()
        perm = torch.randperm(cut)
        for b in range(0, cut, 64):
            i = perm[b:b + 64]
            opt.zero_grad()
            loss = pinball(model(t[0][i], t[1][i], t[2][i]), t[3][i], taus)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = pinball(model(t[0][cut:], t[1][cut:], t[2][cut:]), t[3][cut:], taus).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    model.load_state_dict(best_state)
    model.eval()
    outs = []
    with torch.no_grad():
        for W, F, la in tests:
            outs.append(model(torch.tensor(W), torch.tensor(F), torch.tensor(la[:, None])).numpy()
                        if len(W) else np.zeros((0, len(TAUS))))
    return outs


def run_horizon(args):
    h, use_fire = args
    torch.set_num_threads(2)
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index) if use_fire else None
    fut = load_nwp_fut()
    idx = city.index
    y = city["pm25"].shift(-h)
    X_pp = assemble(city, mats, h, None, fires)[0]
    X_nwp = assemble(city, mats, h, None, fires, fut=fut)[0]
    seq_cols, fut_cols = split_columns(X_pp)
    tdate = idx + pd.Timedelta(days=h)
    nwp_ok = (tdate >= pd.Timestamp(NWP_START)) & X_nwp["f_logVha"].notna().to_numpy()
    logc = np.log(city["pm25"]).ffill(limit=3).fillna(np.log(80.0)).to_numpy(dtype=np.float32)
    z = np.log(y).to_numpy(dtype=np.float32)
    rows = {"cnnbilstm": [], "tide": []}
    t0 = time.time()
    for Y in YEARS:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & np.isfinite(z)
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & np.isfinite(z)
        ten = te & nwp_ok
        trainX = X_pp[tr]
        _, _, stats = prep(trainX, seq_cols, fut_cols)
        Wpp, Fpp, _ = prep(X_pp, seq_cols, fut_cols, stats)
        Wnw, Fnw, _ = prep(X_nwp, seq_cols, fut_cols, stats)
        sets = [("pp", te, Wpp, Fpp)] + ([("nwp", ten, Wnw, Fnw)] if ten.any() else [])
        tests = [(W[s], F[s], logc[s]) for _, s, W, F in sets]
        for kind in rows:
            acc = [np.zeros((s.sum(), len(TAUS))) for _, s, _, _ in sets]
            for seed in SEEDS:
                o = train_predict(kind, Wpp[tr], Fpp[tr], logc[tr], z[tr], tests, seed)
                for a, b in zip(acc, o):
                    a += b / len(SEEDS)
            for (mode, s, _, _), q in zip(sets, acc):
                df = pd.DataFrame({"issue": idx[s], "target": tdate[s], "year": Y, "mode": mode, "h": h,
                                   "y": y[s].to_numpy()})
                q = np.sort(q, axis=1)
                for k in range(len(TAUS)):
                    df[f"z{k}"] = q[:, k]
                rows[kind].append(df)
        print(f"h={h} Y={Y} {time.time() - t0:.0f} s", flush=True)
    return h, {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}


def main(use_fire="1"):
    out = RESULTS / "main"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for h, res in pool.map(run_horizon, [(h, bool(int(use_fire))) for h in (1, 2, 3)]):
            for name, df in res.items():
                df.to_parquet(out / f"raw_{name}_h{h}.parquet", index=False)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(*sys.argv[1:])
