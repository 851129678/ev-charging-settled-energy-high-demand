import heapq
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def load_sessions(city: str):
    files = sorted((PROC / city).glob("*_sessions.pkl"))
    per_site = {p.stem.replace("_sessions", ""): pd.read_pickle(p)[["start", "end", "energy"]].sort_values("start").reset_index(drop=True) for p in files}
    raw_all = pd.concat(per_site.values(), ignore_index=True)
    return per_site, raw_all


def build_targets(raw_all: pd.DataFrame, city: str, H: int = 3, q: float = 0.75) -> pd.DataFrame:
    episodes = [("2024-01-01", "2025-01-01")] if city == "SH" else [("2025-01-01", "2025-02-01"), ("2025-07-01", "2025-08-01")]
    rows = []
    for start_s, end_s in episodes:
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        grid = pd.date_range(start, end, freq="1h", inclusive="left")
        d = raw_all[(raw_all["end"] >= start) & (raw_all["end"] < end)]
        y = d.set_index("end")["energy"].resample("1h").sum().reindex(grid, fill_value=0.0).to_numpy()
        n = len(y)
        cum = np.r_[0.0, np.cumsum(y)]
        target = np.full(n, np.nan)
        target[:-H] = cum[1 + H:] - cum[1:n - H + 1]
        for j in range(168, n - H):
            origin = grid[j] + pd.Timedelta(hours=1)
            hist = target[max(0, j - 672):j - H + 1]
            hist = hist[np.isfinite(hist)]
            if len(hist) < 72:
                continue
            threshold = float(np.quantile(hist, q))
            if threshold <= 0:
                continue
            s7 = float(np.mean([target[j - 24 * k] for k in range(1, 8)]))
            rows.append(dict(
                origin=origin, target_end=origin + pd.Timedelta(hours=H),
                target=float(target[j]), threshold=threshold,
                truth=int(target[j] >= threshold),
                daily=float(target[j - 24]), weekly=float(target[j - 168]), s7=s7
            ))
    return pd.DataFrame(rows)


def compute_session_view(per_site: dict, origins: pd.Series, H: int = 3) -> np.ndarray:
    grid = origins.astype("int64").to_numpy() / 3.6e12
    total = np.zeros((len(origins), 6), dtype=float)
    for d in per_site.values():
        s = d["start"].astype("int64").to_numpy() / 3.6e12
        e = d["end"].astype("int64").to_numpy() / 3.6e12
        du, en = e - s, d["energy"].to_numpy(float)
        hour = d["start"].dt.hour.to_numpy()
        week = (d["start"].dt.dayofweek.to_numpy() >= 5).astype(int)
        ptr, heap, alive, oldcut, pools = 0, [], set(), None, {}
        for idx_t, t in enumerate(grid):
            while ptr < len(s) and s[ptr] <= t:
                if e[ptr] > t:
                    alive.add(ptr)
                    heapq.heappush(heap, (e[ptr], ptr))
                ptr += 1
            while heap and heap[0][0] <= t:
                _, k = heapq.heappop(heap)
                alive.discard(k)
            cut = np.floor(t / 24) * 24
            if cut != oldcut:
                pools = {}
                allh = np.flatnonzero(e <= cut)
                for days in [14, 60, 180]:
                    hi = allh[e[allh] > cut - days * 24]
                    if len(hi) < 30:
                        hi = allh
                    for wh in [-1, 0, 1]:
                        for hh in [-1] + list(range(24)):
                            ix = hi
                            if hh >= 0:
                                hd = np.abs(hour[ix] - hh)
                                ix = ix[np.minimum(hd, 24 - hd) <= 1]
                            if wh >= 0:
                                ix = ix[week[ix] == wh]
                            if len(ix) < 30:
                                ix = hi
                            order = ix[np.argsort(du[ix])]
                            pools[(days, wh, hh)] = (du[order], np.r_[0.0, np.cumsum(en[order])])
                oldcut = cut
            if not alive:
                continue
            ids = np.array(sorted(alive), dtype=int)
            age, w_ids, h_ids = t - s[ids], week[ids], hour[ids]
            col = 0
            for days in [14, 60, 180]:
                for conditional in [False, True]:
                    val = 0.0
                    for wh in (0, 1):
                        w_mask = w_ids == wh
                        if not w_mask.any():
                            continue
                        for hh in np.unique(h_ids[w_mask]):
                            ages = age[w_mask & (h_ids == hh)]
                            dd, cs = pools[(days, wh if conditional else -1, int(hh) if conditional else -1)]
                            if not len(dd):
                                continue
                            lo = np.searchsorted(dd, ages, side="right")
                            den = len(dd) - lo
                            high = np.searchsorted(dd, ages + H, side="right")
                            mean = np.divide(cs[high] - cs[lo], den, out=np.zeros(len(ages)), where=den > 0)
                            val += mean.sum()
                    total[idx_t, col] += val
                    col += 1
    return total


def compute_arrival_view(raw_all: pd.DataFrame, origins: pd.Series, H: int = 3, W_arr_days: int = 7) -> np.ndarray:
    raw_sorted = raw_all.sort_values("end")
    ends = raw_sorted["end"].astype("int64").to_numpy() / 3.6e12
    starts = np.sort(raw_sorted["start"].astype("int64").to_numpy() / 3.6e12)
    duration = (raw_sorted["end"] - raw_sorted["start"]).dt.total_seconds().to_numpy() / 3600.0
    energy = raw_sorted["energy"].to_numpy(float)
    grid = origins.astype("int64").to_numpy() / 3.6e12
    mids = [h + 0.5 for h in range(H)]
    win_h = W_arr_days * 24.0
    out = np.zeros((len(origins), 4), dtype=float)
    for i, t in enumerate(grid):
        lo = np.searchsorted(ends, t - win_h)
        hi = np.searchsorted(ends, t, side="left")
        en, du = energy[lo:hi], duration[lo:hi]
        prior_counts = np.array([
            np.searchsorted(starts, t - 24 * k + H, side="left") - np.searchsorted(starts, t - 24 * k, side="left")
            for k in range(1, max(7, W_arr_days) + 1)
        ], dtype=float)
        recent_rate = (np.searchsorted(starts, t, side="left") - np.searchsorted(starts, t - H, side="left")) / float(H)
        marked_sum = sum(float(np.mean(en * (du <= mh))) for mh in mids) if len(en) else 0.0
        rates = np.array([prior_counts[0] / H, prior_counts[6] / H, prior_counts[:W_arr_days].mean() / H, recent_rate])
        out[i] = rates * marked_sum
    return out


def rolling_ridge_predict(df_a: pd.DataFrame, F: np.ndarray, city: str, alpha: float = 100.0, offset_h: int = 0, window_d: int = 0):
    ts = pd.Timestamp("2025-07-11 03:00" if city == "BJ" else "2024-10-01")
    Y = df_a["target"].to_numpy(float)
    test_mask = df_a["origin"].ge(ts).to_numpy()
    pred = np.full(len(df_a), np.nan)
    ids = df_a.index[test_mask]
    cuts = sorted(((df_a["origin"].iloc[ids] - pd.Timedelta(hours=offset_h)).dt.floor("D") + pd.Timedelta(hours=offset_h)).unique())
    for cut in cuts:
        cut = pd.Timestamp(cut)
        tr = np.flatnonzero(df_a["target_end"].le(cut) & (df_a["origin"].ge(cut - pd.Timedelta(days=window_d)) if window_d else True))
        if len(tr) < 72:
            tr = np.flatnonzero(df_a["target_end"].le(cut))
        q_ix = np.flatnonzero(df_a["origin"].ge(max(ts, cut)) & df_a["origin"].lt(cut + pd.Timedelta(days=1)))
        if not len(q_ix):
            continue
        sc = StandardScaler().fit(F[tr])
        m = Ridge(alpha=alpha).fit(sc.transform(F[tr]), Y[tr])
        pred[q_ix] = np.maximum(0.0, m.predict(sc.transform(F[q_ix])))
    z = (pred[test_mask] >= df_a["threshold"].to_numpy()[test_mask]).astype(int)
    return pred[test_mask], z, df_a[test_mask].reset_index(drop=True)


def evaluate_binary(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(n=int(len(y_true)), acc=acc, prec=prec, rec=rec, f1=f1, tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def block_bootstrap_paired(origins, y_true, pred_a, pred_b, block_mode="7d", B=2000, seed=20261108):
    origins = pd.to_datetime(origins)
    y_true = np.asarray(y_true, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)
    rng = np.random.default_rng(seed)

    if block_mode == "7d":
        df = pd.DataFrame({"day": origins.dt.floor("D"), "y": y_true, "a": pa, "b": pb})
        blocks = []
        for _, g in df.groupby("day", sort=True):
            yy, aa, bb = g["y"].to_numpy(), g["a"].to_numpy(), g["b"].to_numpy()
            blocks.append([
                len(g),
                int((aa == yy).sum()), int(((aa == 1) & (yy == 1)).sum()), int(((aa == 1) & (yy == 0)).sum()), int(((aa == 0) & (yy == 1)).sum()),
                int((bb == yy).sum()), int(((bb == 1) & (yy == 1)).sum()), int(((bb == 1) & (yy == 0)).sum()), int(((bb == 0) & (yy == 1)).sum()),
            ])
        blocks = np.array(blocks, dtype=float)
        L = len(blocks)
        k_len = 7
        n_draws = int(np.ceil(L / k_len))
        d_acc = np.empty(B)
        d_f1 = np.empty(B)
        for i in range(B):
            starts = rng.integers(0, L, n_draws)
            ix = np.concatenate([(s + np.arange(k_len)) % L for s in starts])[:L]
            c = blocks[ix].sum(0)
            aa_acc = c[1] / c[0]
            bb_acc = c[5] / c[0]
            aa_f1 = 2 * c[2] / (2 * c[2] + c[3] + c[4]) if (2 * c[2] + c[3] + c[4]) > 0 else 0.0
            bb_f1 = 2 * c[6] / (2 * c[6] + c[7] + c[8]) if (2 * c[6] + c[7] + c[8]) > 0 else 0.0
            d_acc[i] = aa_acc - bb_acc
            d_f1[i] = aa_f1 - bb_f1
    else:
        k_len = int(block_mode.replace("h", ""))
        L = len(y_true)
        n_draws = int(np.ceil(L / k_len))
        arr = np.column_stack([
            (pa == y_true).astype(int),
            ((pa == 1) & (y_true == 1)).astype(int),
            ((pa == 1) & (y_true == 0)).astype(int),
            ((pa == 0) & (y_true == 1)).astype(int),
            (pb == y_true).astype(int),
            ((pb == 1) & (y_true == 1)).astype(int),
            ((pb == 1) & (y_true == 0)).astype(int),
            ((pb == 0) & (y_true == 1)).astype(int),
        ])
        d_acc = np.empty(B)
        d_f1 = np.empty(B)
        for i in range(B):
            starts = rng.integers(0, L, n_draws)
            ix = np.concatenate([(s + np.arange(k_len)) % L for s in starts])[:L]
            c = arr[ix].sum(0)
            aa_acc = c[0] / L
            bb_acc = c[4] / L
            aa_f1 = 2 * c[1] / (2 * c[1] + c[2] + c[3]) if (2 * c[1] + c[2] + c[3]) > 0 else 0.0
            bb_f1 = 2 * c[5] / (2 * c[5] + c[6] + c[7]) if (2 * c[5] + c[6] + c[7]) > 0 else 0.0
            d_acc[i] = aa_acc - bb_acc
            d_f1[i] = aa_f1 - bb_f1

    return dict(
        block_mode=block_mode,
        d_acc_pp=float((evaluate_binary(y_true, pa)["acc"] - evaluate_binary(y_true, pb)["acc"]) * 100),
        d_acc_lo95_pp=float(np.quantile(d_acc, 0.025) * 100),
        d_acc_hi95_pp=float(np.quantile(d_acc, 0.975) * 100),
        d_f1_pp=float((evaluate_binary(y_true, pa)["f1"] - evaluate_binary(y_true, pb)["f1"]) * 100),
        d_f1_lo95_pp=float(np.quantile(d_f1, 0.025) * 100),
        d_f1_hi95_pp=float(np.quantile(d_f1, 0.975) * 100),
    )


if __name__ == "__main__":
    rows = []
    boot_rows = []
    update_rows = []
    for city in ["BJ", "SH"]:
        per_site, raw_all = load_sessions(city)
        df_a = build_targets(raw_all, city, H=3, q=0.75)
        sess = compute_session_view(per_site, df_a["origin"], H=3)
        arr = compute_arrival_view(raw_all, df_a["origin"], H=3, W_arr_days=7)
        F = np.c_[arr, sess]
        preds = {}
        sub_ref = None
        for name, mat in [("Full", F), ("WithoutArrivalView", sess), ("WithoutSessionView", arr)]:
            _, z, sub = rolling_ridge_predict(df_a, mat, city, alpha=100.0)
            preds[name] = z
            sub_ref = sub
            rows.append(dict(city=city, model=name, **evaluate_binary(sub["truth"], z)))
        for hour, days in [(0, 0), (6, 0), (12, 0), (18, 0), (0, 90), (0, 120), (0, 180)]:
            _, state, evaluation = rolling_ridge_predict(df_a, F, city, offset_h=hour, window_d=days)
            update_rows.append(dict(city=city, fit_hour=hour, history_days=days,
                                    **evaluate_binary(evaluation["truth"], state)))
        for name in ["WithoutArrivalView", "WithoutSessionView"]:
            for mode in ["7d", "24h", "72h"]:
                b = block_bootstrap_paired(sub_ref["origin"], sub_ref["truth"], preds["Full"], preds[name], block_mode=mode)
                boot_rows.append(dict(city=city, comparison=f"Full_vs_{name}", **b))
    pd.DataFrame(rows).to_csv(OUT / "as_fuse_main_and_ablations.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(boot_rows).to_csv(OUT / "block_bootstrap_summary.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(update_rows).to_csv(OUT / "training_updates.csv", index=False)
