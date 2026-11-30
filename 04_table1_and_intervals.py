"""Recompute Table 1 and the paired accuracy differences from archived hourly decisions."""
from importlib import import_module
from pathlib import Path
import pandas as pd

model = import_module("02_run_as_fuse_and_ablations")
ROOT = Path(__file__).resolve().parent
SEASONAL = ["前一日同时段", "前一周同时段", "近七日同时段均值"]


def run():
    metrics, intervals = [], []
    for city, best in [("BJ", "RandomForest"), ("SH", "ExtraTrees")]:
        data = pd.read_csv(ROOT / "evaluation" / f"{city}_hourly_states.csv").sort_values("origin")
        if data.origin.duplicated().any():
            raise ValueError(f"Duplicate forecast times in {city}")
        labels = data["truth"]
        columns = SEASONAL + [c for c in data if c.endswith("/默认")] + ["本文模型"]
        for name in columns:
            metrics.append(dict(city=city, model=name, **model.evaluate_binary(labels, data[name])))
        comparators = [f"相同双视图输入/{best}/默认", "移除到达视图", "移除会话视图"]
        if city == "SH":
            comparators += ["近七日同时段均值", "历史输入/RandomForest/默认", "历史与会话统计/LightGBM/默认"]
        for name in comparators:
            for block in ("7d", "24h", "72h"):
                score = model.block_bootstrap_paired(data.origin, labels, data["本文模型"], data[name], block_mode=block)
                intervals.append(dict(city=city, comparator=name, **score))
    pd.DataFrame(metrics).to_csv(model.OUT / "table1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(model.OUT / "paired_comparisons.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    run()
