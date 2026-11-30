"""Re-fit the seven manuscript configurations on common rolling origins."""
import argparse
from importlib import import_module
import numpy as np
import pandas as pd

model = import_module("02_run_as_fuse_and_ablations")
SETTINGS = [(3, .75, 7), (1, .75, 7), (2, .75, 7), (3, .70, 7),
            (3, .80, 7), (3, .75, 14), (3, .75, 28)]


def run():
    rows = []
    for city in ["BJ", "SH"]:
        sites, raw = model.load_sessions(city)
        base = model.build_targets(raw, city, H=3, q=.75)
        origins = base["origin"]
        sessions, arrivals = {}, {}
        for hours, quantile, days in SETTINGS:
            targets = model.build_targets(raw, city, H=hours, q=quantile)
            targets = targets.set_index("origin").loc[origins].reset_index()
            if hours not in sessions:
                sessions[hours] = model.compute_session_view(sites, origins, H=hours)
            key = (hours, days)
            if key not in arrivals:
                arrivals[key] = model.compute_arrival_view(raw, origins, H=hours, W_arr_days=days)
            session, arrival = sessions[hours], arrivals[key]
            matrices = {"Full": np.c_[arrival, session], "WithoutArrival": session,
                        "WithoutSession": arrival}
            for variant, matrix in matrices.items():
                energy, state, evaluation = model.rolling_ridge_predict(targets, matrix, city)
                scores = model.evaluate_binary(evaluation["truth"], state)
                rows.append(dict(city=city, H=hours, q=quantile, W=days, model=variant, **scores))
                if variant == "Full":
                    frame = evaluation[["origin", "target", "threshold", "truth"]].copy()
                    frame["prediction"], frame["state"] = energy, state
                    frame.to_csv(model.OUT / f"{city}_H{hours}_q{quantile:g}_W{days}.csv", index=False)
            print(city, hours, quantile, days, flush=True)
    summary = pd.DataFrame(rows)
    export_sensitivity(summary)


def export_sensitivity(summary):
    summary.to_csv(model.OUT / "sensitivity_all.csv", index=False)
    summary[summary.model.eq("Full")].to_csv(model.OUT / "table2.csv", index=False)

    # Keep the original repository's individual sensitivity CSVs available.
    for column, label, subset in [
        ("H", "H_hours", summary[(summary.q == .75) & (summary.W == 7)]),
        ("q", "q", summary[(summary.H == 3) & (summary.W == 7)]),
        ("W", "W_arr_days", summary[(summary.H == 3) & (summary.q == .75)]),
    ]:
        filename = {"H": "sensitivity_H.csv", "q": "sensitivity_q.csv",
                    "W": "sensitivity_Warr.csv"}[column]
        subset = subset.sort_values(["city", column], kind="stable")
        fields = ["city", column, "model", "n", "acc", "prec", "rec", "f1", "tp", "tn", "fp", "fn"]
        subset[fields].rename(columns={column: label, "model": "variant"}).to_csv(
            model.OUT / filename, index=False, encoding="utf-8-sig")



def check_shanghai_one_hour():
    """Secondary run using all available one-hour origins in Shanghai."""
    sites, raw = model.load_sessions("SH")
    targets = model.build_targets(raw, "SH", H=1, q=.75)
    session = model.compute_session_view(sites, targets.origin, H=1)
    arrival = model.compute_arrival_view(raw, targets.origin, H=1, W_arr_days=7)
    scores = []
    for name, features in [("Full", np.c_[arrival, session]), ("WithoutArrival", session)]:
        _, state, evaluation = model.rolling_ridge_predict(targets, features, "SH")
        scores.append(dict(city="SH", H=1, model=name, **model.evaluate_binary(evaluation.truth, state)))
    pd.DataFrame(scores).to_csv(model.OUT / "shanghai_1h_all_available.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shanghai-1h-all", action="store_true",
                        help="Reproduce the separate one-hour check on 2,208 origins.")
    if parser.parse_args().shanghai_1h_all:
        check_shanghai_one_hour()
    else:
        run()
