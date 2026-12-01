"""
Phase 6, Task 1: what the per-class chronological split of CICIDS2017 does
to the window features.

Each class is split 72/8/20 on its own timeline, so partitions interleave
in time: one class's test rows can precede another's fit rows. Phase 5 (40)
built the windows of fit and validation rows over all flows except the
held-out family's fit/validation flows. This measures, for every held-out
family F, the share of known fit and validation rows whose 10 s window
(same source IP, start in (t - 10 s, t]) contains

  (a) a test-partition flow of F   (outer test traffic of the unknown)
  (b) any test-partition flow      (outer test traffic of any class)

and the share of test rows of each class that are EARLIER than the last
fit row of some other class (how far the split departs from one time cut).

Writes <data_cic>/phase6/cicids_window_audit.json.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("n51", HERE / "51_nested_inner.py")
n51 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n51)

def in_window_counts(gid, t, flag, w=10.0):
    """For every row, the number of flagged rows of the same group with
    start in (t - w, t] (the row itself included if flagged)."""
    key = gid.astype(np.float64) * 1e7 + t
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cum = np.r_[0, np.cumsum(flag[order])]
    hi = np.searchsorted(ks, key, side="right")
    lo = np.searchsorted(ks, key - w, side="right")
    return cum[hi] - cum[lo]

def main():
    c40, df, V, _ = n51.cic_cache()
    names = sorted(c40.FAMILIES + ["Normal"])
    cls = {n: i for i, n in enumerate(names)}
    lab = df["family"].notna().to_numpy()
    y = np.full(len(df), -1)
    y[lab] = df.loc[lab, "family"].map(cls).to_numpy()
    part = c40.split_by_class(df)
    gid = df["Src IP"].astype("category").cat.codes.to_numpy()
    t = df["ts"].astype("datetime64[s]").astype(np.int64).to_numpy().astype(np.float64)
    t -= t.min()
    test_any = (part == "test")
    out = {"per_family": {}}
    any_cnt = in_window_counts(gid, t, test_any.astype(np.int64))
    for F in c40.FAMILIES:
        h = cls[F]
        trainside = (y >= 0) & (y != h) & np.isin(part, ["fit", "val"])
        cnt = in_window_counts(gid, t, ((y == h) & test_any).astype(np.int64))
        out["per_family"][F] = {
            "known_trainside_rows": int(trainside.sum()),
            "share_with_heldout_test_flow": float((cnt[trainside] > 0).mean()),
            "share_with_any_test_flow": float(((any_cnt - 0)[trainside] > 0).mean()),
            "n_with_heldout_test_flow": int((cnt[trainside] > 0).sum()),
        }
    tmin = {n: float(t[(y == cls[n]) & (part == "test")].min()) for n in names}
    fmax = {n: float(t[(y == cls[n]) & (part == "fit")].max()) for n in names}
    out["test_before_other_fit"] = {
        n: {m: float(((y == cls[n]) & (part == "test") & (t < fmax[m])).sum() /
                     max(((y == cls[n]) & (part == "test")).sum(), 1)) for m in names if m != n}
        for n in names}
    out["first_test_vs_last_fit_hours"] = {n: (tmin[n] - fmax[n]) / 3600 for n in names}
    od = n51.SCRATCH / "data_cic" / "phase6"
    od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / "cicids_window_audit.json", "w"), indent=1)
    print(json.dumps(out["per_family"], indent=1))
    print({n: {m: round(v, 3) for m, v in d.items() if v > 0} for n, d in out["test_before_other_fit"].items()})

if __name__ == "__main__":
    main()
