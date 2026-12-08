"""
Phase 6 revision: can CICIDS2017 be split by ONE global time cut?

For every class: its day(s), first and last flow time and row count. Then,
for a set of candidate global partitions (fit < val < test in wall-clock
time), the rows of each class in each partition, and for every held-out
family u the open-set requirements:

  - u has rows in the test partition (something to detect)       >= MIN_TEST
  - u has pseudo-unknown-capable rows before the test period is NOT needed
    (u is removed from training anyway), but every KNOWN attack family
    should have fit rows (otherwise it is not a known class)      >= MIN_FIT
  - known attack families present in the test partition (otherwise known-
    attack macro F1 cannot be measured on test)

Candidates: the global 72/8/20 time quantiles (the analogue of the current
per-class split), and every split at day boundaries (fit = first k days,
val = part of the next, test = the rest).

Writes <data_cic>/phase6/cicids_global_chrono.json and prints a summary.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

S = Path.home() / "tm_scratch"
MIN_FIT, MIN_TEST = 100, 30

def main():
    df = pd.read_parquet(S / "data_cic" / "cache" / "frame.parquet", columns=["ts", "family"])
    df = df[df["family"].notna()].reset_index(drop=True)
    ts = df["ts"]
    fams = sorted(df["family"].unique())
    attacks = [f for f in fams if f != "Normal"]
    day = ts.dt.day_name()
    per_class = {}
    for f in fams:
        m = df["family"] == f
        per_class[f] = {"rows": int(m.sum()), "first": str(ts[m].min()), "last": str(ts[m].max()),
                        "days": {d: int(n) for d, n in day[m].value_counts().items()}}
    cands = {}
    q = ts.quantile([0.72, 0.80])
    cands["global time quantiles 72/8/20"] = (q.iloc[0], q.iloc[1])
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    starts = {d: ts[day == d].min() for d in days}
    for k in range(1, 5):          # fit = days[:k]; val = first 30% of day k; test = rest
        dk = days[k]
        dsub = ts[day == dk]
        v_end = dsub.quantile(0.30)
        cands[f"fit {'-'.join(d[:3] for d in days[:k])} | val first 30% {dk[:3]} | test rest"] = (starts[dk], v_end)
    out = {"per_class": per_class, "candidates": {}}
    for name, (fit_end, val_end) in cands.items():
        part = np.where(ts < fit_end, "fit", np.where(ts < val_end, "val", "test"))
        counts = {f: {p: int(((df["family"] == f) & (part == p)).sum()) for p in ["fit", "val", "test"]} for f in fams}
        folds = {}
        for u in attacks:
            known = [a for a in attacks if a != u]
            folds[u] = {
                "unknown_test_rows": counts[u]["test"],
                "unknown_ok": counts[u]["test"] >= MIN_TEST,
                "known_without_fit": [a for a in known if counts[a]["fit"] < MIN_FIT],
                "known_in_test": [a for a in known if counts[a]["test"] >= MIN_TEST],
                "pseudo_unknown_candidates_in_val": [a for a in known if counts[a]["val"] >= 30],
            }
            folds[u]["feasible"] = folds[u]["unknown_ok"] and not folds[u]["known_without_fit"]
        out["candidates"][name] = {"fit_end": str(fit_end), "val_end": str(val_end), "counts": counts,
                                   "folds": folds,
                                   "n_feasible_folds": sum(v["feasible"] for v in folds.values())}
    (S / "data_cic" / "phase6").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(S / "data_cic" / "phase6" / "cicids_global_chrono.json", "w"), indent=1)
    print("per class:")
    for f, v in per_class.items():
        print(f"  {f:11s} {v['rows']:>8d}  {v['first'][:16]} .. {v['last'][:16]}  {v['days']}")
    for name, c in out["candidates"].items():
        print(f"\n== {name}  (fit < {c['fit_end'][:16]}, val < {c['val_end'][:16]})  feasible folds: {c['n_feasible_folds']}/{len(attacks)}")
        for f in fams:
            print(f"  {f:11s} " + " ".join(f"{p} {c['counts'][f][p]:>8d}" for p in ["fit", "val", "test"]))
        for u, v in c["folds"].items():
            print(f"  held out {u:11s} test rows {v['unknown_test_rows']:>7d}  known w/o fit {v['known_without_fit']}  "
                  f"known in test {v['known_in_test']}  feasible {v['feasible']}")

if __name__ == "__main__":
    main()
