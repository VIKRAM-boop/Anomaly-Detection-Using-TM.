"""
Phase 6 revision: copy the raw experimental outputs into the repository
(paper 3/results/phase6/) and flatten them into CSV tables.

Copied as produced (JSON):
  <ds>/pair_*/results.json          inner-loop results: every candidate x inner
                                    fold x rule x budget, with sizes (51)
  <ds>/selection.json               strict selection + fallback order (54)
  <ds>/selection_v1_meansize.json   v1 selection (mean-size eligibility)
  <ds>/outer_v2.json                five-seed outer summaries (55)
  <ds>/outer_cache_v2.json          per fold x configuration x seed: metrics,
                                    rejection counts, calibrated thresholds,
                                    model and pipeline bytes (55)
  <ds>/outer_budget_enforcement.json accepted rank / rejected refits /
                                    infeasible per fold (55)
  <ds>/outer_encoders.json          refitted encoder sizes + verification
  <ds>/outer_v1_3seed_meansize.json, outer_cache_v1.json   v1 (before)
  <ds>/benchmark_v2.json            inference cost (56); unsw/benchmark_v1.json
  task2/                            score_mechanisms*.json, score_histograms_*,
                                    explanation JSONs (53, 32)
  cicids/                           window audit (52), global-chronology
                                    feasibility (59)
  logs/                             execution logs of every step
  drivers/                          the shell drivers that ran Phases 5-6
  inputs/tuned_<ds>/                tuned TM configurations read by training

CSV (csv/):
  outer_seedwise_familywise_<ds>.csv   one row per system x size budget x fold
                                       x seed x operating budget
  thresholds_<ds>.csv                  calibrated thresholds per row above
  selection_<ds>.csv                   chosen configuration per system x budget
                                       x fold, inner scores, sizes, rank
  inner_candidates_<ds>.csv            every inner result row (51)
  benchmark_<ds>.csv                   inference cost per run

Usage: 60_export_results.py
"""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "phase6"
S = Path.home() / "tm_scratch"
P6 = S / "phase6"
DATA = {"unsw": S / "data_v2", "cic": S / "data_cic"}

def cp(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    print("missing:", src)
    return False

def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def cfg_str(c):
    return json.dumps(c, sort_keys=True)

def main():
    for ds in ["unsw", "cic"]:
        src, dst = P6 / ds, OUT / ds
        for p in sorted(src.glob("pair_*/results.json")):
            cp(p, dst / p.parent.name / "results.json")
        for n in ["selection.json", "selection_v1_meansize.json", "outer_v2.json", "outer_cache_v2.json",
                  "outer_budget_enforcement.json", "outer_encoders.json", "outer_v1_3seed_meansize.json",
                  "outer_cache_v1.json", "benchmark_v2.json", "benchmark_v1.json"]:
            if (src / n).exists():
                cp(src / n, dst / n)
        # ---- CSV: outer seed-wise x family-wise ----
        enf = json.load(open(src / "outer_budget_enforcement.json"))
        cache = json.load(open(src / "outer_cache_v2.json"))
        rows, trows, srows = [], [], []
        sel = json.load(open(src / "selection.json"))["selection"]
        for u, by in enf.items():
            for key, o in by.items():
                if key.startswith("_"):
                    continue
                system, bname = key.split("|")
                s_sel = sel.get(system, {}).get(bname, {}).get(u) or {}
                base = {"dataset": ds, "system": system, "size_budget": bname, "outer_fold": u,
                        "status": o.get("status")}
                if o.get("status") != "ok":
                    srows.append({**base, "smallest_candidate_bytes": s_sel.get("smallest_candidate_bytes"),
                                  "rejected_after_refit": json.dumps(o.get("attempts", []))})
                    continue
                c = o["chosen"]
                srows.append({**base, "accepted_rank": o["rank"], "config": cfg_str(
                    {k: c[k] for k in ("family", "resampling", "arch", "mech", "model", "repr", "cfg") if k in c}),
                    "rule": c["rule"], "inner_J": c["J"], "inner_pseudo_unknown_recall": c["pu_recall"],
                    "inner_known_attack_f1": c["katk_f1"], "inner_pipeline_bytes_max": c["size_max"],
                    "inner_pipeline_bytes_mean": c["size_compact"], "n_eligible_candidates": c.get("n_candidates"),
                    "inner_folds": json.dumps(s_sel.get("inner")),
                    "refit_pipeline_bytes_per_seed": json.dumps(o["pipeline_bytes"]),
                    "refit_model_bytes_per_seed": json.dumps(o["model_bytes"]),
                    "rejected_after_refit": json.dumps(o.get("attempts", []))})
                for i, seed in enumerate([7, 42, 99, 1234, 2024]):
                    kind = "mc" if c.get("family") == "mc" else "bank"
                    mk = ([kind, c["resampling"], c["cfg"]["clauses"], c["cfg"]["T"]] if "arch" in c else
                          [c["model"], c["repr"], c["cfg"]["n_estimators"], c["cfg"].get("max_leaf_nodes") or 0,
                           c["cfg"].get("max_depth") or 0])
                    ck = f"{u}|{json.dumps(mk)}|{seed}|{c.get('arch', c.get('model'))}|{c.get('mech', '')}|{c['rule']}"
                    e = cache[ck]
                    for op in ["0.01", "0.05", "0.10"]:
                        m = e["eval"][f"{c['rule']}|{op}"]
                        cnt = m["counts"]
                        rows.append({**base, "seed": seed, "operating_budget": op, "rule": c["rule"],
                                     **{k: m[k] for k in ("unknown_recall", "unknown_precision", "known_attack_macro_f1",
                                                          "known_rejection", "known_attack_rejection",
                                                          "normal_false_alarm", "unknown_to_normal",
                                                          "unknown_to_known_family", "auroc", "auprc")},
                                     **{f"n_{k}": v for k, v in cnt.items() if k != "class_tp_fp_fn"},
                                     "per_class_tp_fp_fn": json.dumps(cnt["class_tp_fp_fn"]),
                                     "model_bytes": e["model_bytes"], "pipeline_bytes": e["pipeline_bytes"]})
                        trows.append({**base, "seed": seed, "operating_budget": op, "rule": c["rule"],
                                      "thresholds": json.dumps(e["thresholds"].get(op))})
        write_csv(OUT / "csv" / f"outer_seedwise_familywise_{ds}.csv", rows)
        write_csv(OUT / "csv" / f"thresholds_{ds}.csv", trows)
        write_csv(OUT / "csv" / f"selection_{ds}.csv", srows)
        # ---- CSV: every inner row ----
        irows = []
        for p in sorted(src.glob("pair_*/results.json")):
            P = json.load(open(p))
            for kind in ("tm", "trees"):
                for r in P[kind]:
                    irows.append({"dataset": ds, "pair": p.parent.name, "kind": kind,
                                  **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}})
        write_csv(OUT / "csv" / f"inner_candidates_{ds}.csv", irows)
        # ---- CSV: benchmark ----
        bp = src / "benchmark_v2.json"
        if bp.exists():
            B = json.load(open(bp))
            brows = []
            for r in B["runs"].values():
                for mode in ("model", "e2e"):
                    m = r.get(mode, {})
                    brows.append({"dataset": ds, "fold": r["fold"], "seed": r["seed"], "mode": mode,
                                  "used_by": json.dumps(r["used_by"]), "config": cfg_str(r["config"]),
                                  "representation": r["representation"], "encoder_bytes": r["encoder_bytes"],
                                  "model_bytes": r["model_bytes"], "rejection_bytes": r["rejection_bytes"],
                                  "pipeline_bytes": r["pipeline_bytes"],
                                  **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in m.items()}})
            write_csv(OUT / "csv" / f"benchmark_{ds}.csv", brows)
    # ---- Task 2, explanations, CICIDS analyses ----
    for n in ["score_mechanisms.json", "score_histograms_unsw.json", "explain_tm_unclipped.json",
              "explain_tm_unclipped_5seed.json", "explain_tm_clipped_5seed.json"]:
        if (DATA["unsw"] / "phase6" / n).exists():
            cp(DATA["unsw"] / "phase6" / n, OUT / "task2" / n)
    for n in ["score_mechanisms_cic.json", "score_histograms_cic.json"]:
        cp(DATA["cic"] / "phase6" / n, OUT / "task2" / n)
    cp(S / "data_v2" / "phase5" / "explain_compare.json", OUT / "task2" / "explain_compare_phase5_clipped_3seed.json")
    for n in ["cicids_window_audit.json", "cicids_global_chrono.json"]:
        cp(DATA["cic"] / "phase6" / n, OUT / "cicids" / n)
    # ---- logs ----
    for d in ["phase6", "phase6r"]:
        for p in sorted((S / "logs" / d).glob("*.log")):
            cp(p, OUT / "logs" / d / p.name)
    for p in sorted(list(S.glob("phase6*.sh")) + list(S.glob("phase5*.sh"))):
        cp(p, OUT / "drivers" / p.name)
    # tuned TM configurations the training scripts read (Phase 3 tuning output)
    for ds, d in (("unsw", S / "data_v2" / "tuned"), ("cic", S / "data_cic" / "tuned")):
        for p in sorted(d.glob("*.json")):
            cp(p, OUT / "inputs" / f"tuned_{ds}" / p.name)
    print("exported to", OUT)

if __name__ == "__main__":
    main()
