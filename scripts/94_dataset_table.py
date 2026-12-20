"""
Table 1 of the manuscript: per-class record counts in the fit, validation
and test partitions of the outer folds, and the literal count per fold.

Reads the outer-fold arrays (y_val.npy, y_test.npy) and meta.json of
~/tm_scratch/{data_v2,data_cic6}/openset_medium_<family>[_none]. A class's
counts are taken from a fold in which it is known (the held-out family is
relabelled Unknown in its own fold). Writes manuscript/table1_datasets.md
and results/phase7/dataset_counts.json. Read-only on the data.
"""
import json
from pathlib import Path

import numpy as np

HOME = Path.home() / "tm_scratch"
OUT = Path(__file__).resolve().parent.parent
SETS = {"unsw": ("UNSW-NB15", "data_v2", ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                                         "Reconnaissance", "Shellcode", "Worms"]),
        "cic": ("CICIDS2017", "data_cic6", ["Bot", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack"])}

res, lines = {}, ["# Table 1: datasets and partitions", "",
                  "Counts from the outer-fold arrays (`scripts/94_dataset_table.py`). Fit = training-period rows "
                  "before resampling; validation = last part of the training period (UNSW-NB15, chronological) "
                  "or 8% per class (CICIDS2017); test = official test period (UNSW-NB15) or last 20% per class "
                  "(CICIDS2017).", ""]
for ds, (name, root, fams) in SETS.items():
    rows, lits = {}, {}
    for u in fams:
        d = HOME / root / f"openset_medium_{u.lower()}_none"
        m = json.load(open(HOME / root / f"openset_medium_{u.lower()}" / "meta.json"))
        names = m["all_class_names"]
        lits[u] = m["n_literals"]
        yv, yt = np.load(d / "y_val.npy"), np.load(d / "y_test.npy")
        for i, c in enumerate(names):
            if c == u or c in rows or m["fit_class_counts_real"][i] == 0:
                continue
            rows[c] = {"fit": int(m["fit_class_counts_real"][i]), "val": int((yv == i).sum()),
                       "test": int((yt == i).sum())}
        rows.setdefault("_unk", {})[u] = {"val_heldout": int(m["n_val_heldout"]), "test_unknown": int((yt == 99).sum())}
    unk = rows.pop("_unk")
    res[ds] = {"classes": rows, "unknown_per_fold": unk, "n_literals": lits}
    lines += [f"## {name}", "", "| class | fit | validation | test |", "|---|---:|---:|---:|"]
    for c in sorted(rows, key=lambda c: (c != "Normal", c)):
        r = rows[c]
        lines.append(f"| {c} | {r['fit']:,} | {r['val']:,} | {r['test']:,} |")
    tot = {k: sum(r[k] for r in rows.values()) for k in ("fit", "val", "test")}
    lines.append(f"| **total** | {tot['fit']:,} | {tot['val']:,} | {tot['test']:,} |")
    lv = sorted(set(lits.values()))
    lines += ["", f"Boolean literals per outer fold: {lv[0]}" + (f"–{lv[-1]}" if len(lv) > 1 else " in every fold") + " (encoder fitted on each fold's fit rows).", ""]
(OUT / "manuscript" / "table1_datasets.md").write_text("\n".join(lines) + "\n")
(OUT / "results" / "phase7").mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / "results" / "phase7" / "dataset_counts.json", "w"), indent=1)
print("\n".join(lines))
