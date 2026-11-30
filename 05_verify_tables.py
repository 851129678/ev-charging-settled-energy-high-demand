"""Compare local reruns with the reported precision and saved confusion counts."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify(name, keys):
    reference = pd.read_csv(ROOT / "results" / name).set_index(keys).sort_index()
    rerun = pd.read_csv(ROOT / "outputs" / name).set_index(keys).sort_index()
    pd.testing.assert_index_equal(reference.index, rerun.index)
    counts = ["n", "tp", "tn", "fp", "fn"]
    pd.testing.assert_frame_equal(reference[counts], rerun[counts])
    for metric in ["acc", "prec", "rec", "f1"]:
        pd.testing.assert_series_equal(reference[metric].round(4), rerun[metric].round(4))
    print(f"{name}: matched {len(reference)} rows")


if __name__ == "__main__":
    verify("table1.csv", ["city", "model"])
    verify("table2.csv", ["city", "H", "q", "W"])
