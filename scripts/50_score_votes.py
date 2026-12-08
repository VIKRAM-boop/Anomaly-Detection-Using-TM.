"""
Phase 6, Task 2 (stage A): unclipped clause votes of the EXISTING trained
models, so that scoring mechanisms can be compared without retraining.

For every saved run -- UNSW-NB15 family banks and single-stage multi-class
TMs (smote and none), CICIDS2017 family banks -- recomputes the signed
clause-vote sum of every class on validation, test and pseudo-unknown
validation rows WITHOUT the [-T, T] clip (tm_fast.class_votes). Clipping
them reproduces the stored Phase 5 scores; this is asserted on every run.

Writes, next to each run's own outputs:
  votes_{val,test,valheld}.npy   int16; banks (N, n_banks, 2) in the order
                                 [normal, fam<c>...], multi-class (N, C)
  votes_meta.json                T, bank order, active weight per class

Usage: 50_score_votes.py [unsw|cic] ...
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import tm_fast

ROOTS = {"unsw": Path.home() / "tm_scratch" / "data_v2", "cic": Path.home() / "tm_scratch" / "data_cic"}
UNSW_FAMS = ["analysis", "backdoor", "dos", "exploits", "fuzzers", "generic", "reconnaissance",
             "shellcode", "worms"]
CIC_FAMS = ["bot", "bruteforce", "ddos", "dos", "portscan", "webattack"]
SEEDS = [7, 42, 99, 1234, 2024]

def parts(src):
    out = {"val": np.load(src / "X_val.npy", mmap_mode="r"), "test": np.load(src / "X_test.npy", mmap_mode="r")}
    if (src / "X_val_heldout.npy").exists():
        out["valheld"] = np.load(src / "X_val_heldout.npy")
    return out

def do_banks(root, run, src):
    if (run / "votes_meta.json").exists():
        return
    meta = json.load(open(run / "banks_meta.json"))
    order = ["normal"] + [f"fam{c}" for c in meta["families"]]
    models = [tm_fast.load_model(run / "models" / f"{b}.npz") for b in order]
    T = models[0]["T"]
    for p, X in parts(src).items():
        V = np.stack([tm_fast.class_votes(m, X) for m in models], 1)      # (N, B, 2)
        assert np.abs(V).max() < 32767
        if (run / f"{p}_normal.npy").exists():
            for j, b in enumerate(order):
                c = np.clip(V[:, j], -T, T)
                assert np.array_equal(c[:, 1] - c[:, 0], np.load(run / f"{p}_{b}.npy")), (run, p, b)
        np.save(run / f"votes_{p}.npy", V.astype(np.int16))
    json.dump({"T": T, "order": order, "kind": "banks",
               "active_weight": [tm_fast.active_weight(m).tolist() for m in models]},
              open(run / "votes_meta.json", "w"))

def do_mc(root, run, src):
    if (run / "votes_meta.json").exists():
        return
    m = tm_fast.load_model(run / "model.npz")
    T = m["T"]
    for p, X in parts(src).items():
        V = tm_fast.class_votes(m, X)
        assert np.abs(V).max() < 32767
        ref = run / ("valheld_scores.npy" if p == "valheld" else f"{p}_scores.npy")
        if ref.exists():
            assert np.array_equal(np.clip(V, -T, T), np.load(ref)), (run, p)
        np.save(run / f"votes_{p}.npy", V.astype(np.int16))
    json.dump({"T": T, "kind": "mc", "classes": json.load(open(run / "meta.json"))["classes"],
               "active_weight": tm_fast.active_weight(m).tolist()}, open(run / "votes_meta.json", "w"))

def main():
    which = sys.argv[1:] or ["unsw", "cic"]
    for ds in which:
        root = ROOTS[ds]
        fams = UNSW_FAMS if ds == "unsw" else CIC_FAMS
        strategies = ["smote", "none"] if ds == "unsw" else ["smote"]
        for st in strategies:
            sfx = "" if st == "smote" else "_none"
            for fam in fams:
                src = root / f"openset_medium_{fam}{sfx}"
                for seed in SEEDS:
                    for kind, run in (("banks", root / f"banks_medium_{fam}{sfx}_s{seed}"),
                                      ("mc", root / f"single_medium_{fam}{sfx}_s{seed}")):
                        if not run.exists() or (run / "votes_meta.json").exists():
                            continue
                        t0 = time.perf_counter()
                        (do_banks if kind == "banks" else do_mc)(root, run, src)
                        print(f"{ds} {run.name}: {time.perf_counter() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
