import json
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

SH_STATIONS = ["A1", "A2", "A7", "A8", "A9", "A10"]


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = df.copy()
    d["start"] = pd.to_datetime(d["start"], errors="coerce")
    d["end"] = pd.to_datetime(d["end"], errors="coerce")
    d["energy"] = pd.to_numeric(d["energy"], errors="coerce")
    null_time = d["start"].isna() | d["end"].isna()
    bad_order = (~null_time) & (d["end"] <= d["start"])
    bad_energy = (~null_time) & (~bad_order) & ((~np.isfinite(d["energy"])) | (d["energy"] < 0))
    valid = (~null_time) & (~bad_order) & (~bad_energy)
    stats = {
        "raw_rows": int(len(d)),
        "valid_rows": int(valid.sum()),
        "invalid_rows": int((~valid).sum()),
        "invalid_null_time": int(null_time.sum()),
        "invalid_end_le_start": int(bad_order.sum()),
        "invalid_energy": int(bad_energy.sum()),
    }
    return d.loc[valid, ["start", "end", "energy"]].sort_values("start").reset_index(drop=True), stats


def prepare_beijing():
    bj_dir = RAW / "beijing"
    cols = ["station_id", "charge_start_time", "charge_end_time", "total_elec_kwh"]
    jan_raw = pd.read_parquet(bj_dir / "orders_2025-01_public.parquet", columns=cols)
    jul_raw = pd.read_parquet(bj_dir / "orders_2025-07_public.parquet", columns=cols)

    jan_valid = jan_raw[
        jan_raw["charge_start_time"].notna()
        & jan_raw["charge_end_time"].notna()
        & (jan_raw["charge_end_time"] > jan_raw["charge_start_time"])
        & np.isfinite(jan_raw["total_elec_kwh"])
        & (jan_raw["total_elec_kwh"] >= 0)
    ].copy()
    jan_valid["day"] = jan_valid["charge_end_time"].dt.date
    elig = jan_valid.groupby("station_id").agg(n=("station_id", "size"), days=("day", "nunique"))
    elig = elig[(elig["n"] >= 720) & (elig["days"] >= 28)].sort_index()

    batch1 = sorted(np.random.default_rng(20261107).choice(elig.index.to_numpy(), 12, replace=False).tolist())
    elig2 = elig.drop(index=batch1)
    batch2 = sorted(np.random.default_rng(20261108).choice(elig2.index.to_numpy(), 12, replace=False).tolist())
    stations = sorted(batch1 + batch2)

    both = pd.concat([jan_raw[jan_raw["station_id"].isin(stations)], jul_raw[jul_raw["station_id"].isin(stations)]], ignore_index=True)
    both = both.rename(columns={"charge_start_time": "start", "charge_end_time": "end", "total_elec_kwh": "energy"})
    out_dir = PROC / "BJ"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = {"eligible_jan_stations": int(len(elig)), "selected_stations": stations, "per_station": {}}
    for st in stations:
        cleaned, st_stats = clean_orders(both[both["station_id"] == st])
        cleaned.to_pickle(out_dir / f"BJ_{st}_sessions.pkl")
        audit["per_station"][st] = st_stats
    return audit


def prepare_shanghai():
    wb = load_workbook(RAW / "shanghai" / "charging session.xlsx", read_only=True, data_only=True)
    out_dir = PROC / "SH"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = {"selected_stations": SH_STATIONS, "per_station": {}}
    for st in SH_STATIONS:
        rows = [(r[0], r[1], r[2]) for r in wb[st].iter_rows(min_row=2, max_col=3, values_only=True) if r[0] is not None]
        raw_df = pd.DataFrame(rows, columns=["start", "end", "energy"])
        cleaned, st_stats = clean_orders(raw_df)
        cleaned.to_pickle(out_dir / f"{st}_sessions.pkl")
        audit["per_station"][st] = st_stats
    wb.close()
    return audit


if __name__ == "__main__":
    summary = {"beijing": prepare_beijing(), "shanghai": prepare_shanghai()}
    (PROC / "data_cleaning_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
