"""
TM implementation audit: every table of TM_IMPLEMENTATION_AUDIT.md, built
from the raw JSON outputs in ~/tm_scratch/audit (nothing typed by hand).

Writes paper 3/AUDIT_TABLES.md (relative to this script's parent folder).
Usage: 75_audit_tables.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUD = HERE.parent / "results" / "audit"          # the committed copy of ~/tm_scratch/audit
OUT = HERE.parent / "AUDIT_TABLES.md"
NAMES = {"unsw": "UNSW-NB15", "cic": "CICIDS2017"}


def J(p):
    f = AUD / p
    return json.load(open(f)) if f.exists() else None


def pct(x, d=1):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{d}f}"


def msd(v, d=1):
    if not v or not np.isfinite(v[0]):
        return "–"
    return f"{100 * v[0]:.{d}f} ± {100 * v[1]:.{d}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ------------------------------------------------------------------ Task 1

def t1():
    out = ["## T1. Native tmu vs custom (tm_fast) vs independent reference inference\n"]
    for ds in ("unsw", "cic"):
        r = J(f"task1_inference_{ds}.json")
        if not r:
            continue
        r = r[ds]
        out.append(f"### {NAMES[ds]} (held-out family {r['held_out']}; {r['n_eval_val']} validation + "
                   f"{r['n_eval_unknown']} pseudo-unknown rows; {r['cfg']['clauses']} clauses, T = {r['cfg']['T']}, "
                   f"s = {r['cfg']['s']}, {r['cfg']['epochs']} epochs)\n")
        rows = []
        for m in r["models"]:
            c = m["classes"]
            rows.append([m["weights"], m["model"], m["kind"], m["n_train"],
                         sum(x["custom_vs_native"] for x in c), sum(x["reference_vs_native"] for x in c),
                         sum(x["native_incremental_vs_plain"] for x in c),
                         sum(x["include_custom_vs_reference"] for x in c),
                         sum(x["weights_custom_vs_native"] for x in c),
                         sum(x["accessor_state_mismatch"] + x["accessor_action_mismatch"] for x in c),
                         m["unclipped_mismatch"], m["clipped_mismatch"], m["reference_vote_mismatch"],
                         m["label_mismatch_custom"], m["margin_mismatch"], f"{m['normalised_abs_diff']:.0e}",
                         m["max_abs_weight"], m["compact_weight_mismatch"],
                         pct(m["saturated_rows"]), pct(m["tie_rows_clipped"])])
        out.append(table(["weights", "model", "kind", "train rows", "clause act. custom≠native",
                          "clause act. reference≠native", "tmu incremental≠plain", "include custom≠reference",
                          "weights custom≠native", "TA state/action vs tmu accessors", "unclipped votes ≠",
                          "clipped scores ≠", "reference votes ≠", "labels ≠ tmu.predict", "margins ≠",
                          "normalised max |Δ|", "max |w|", "compact-format weights ≠", "rows saturated %",
                          "rows with tied top score %"], rows))
        d = r["decisions"]
        out.append("\nDecisions computed from native and from custom votes with identical code "
                   "(51.mech_scores; 18 Calibrated; 24 SingleStage; 51 RelCal / RelSingle):\n")
        out.append(table(["weights", "model set", "decisions compared", "decisions ≠", "max |Δ threshold|",
                          "score mechanisms max |Δ|"],
                         [[w, k, d[w][k]["n_decisions"], d[w][k]["decision_mismatch"],
                           f"{d[w][k]['threshold_max_abs_diff']:.0e}",
                           ", ".join(f"{a} {b:.0e}" for a, b in d[w][k]["score_max_abs_diff"].items())]
                          for w in d for k in ("banks", "mc")]))
        out.append(f"\nLiteral order (tmu encoder, x then NOT x): {r['literal_order_mismatch_bits']} mismatching bits.\n")
    return "\n".join(out)


# ------------------------------------------------------------------ Task 2

def t2():
    r = J("task2_synthetic.json")
    if not r:
        return ""
    out = ["## T2. Synthetic Boolean problems\n",
           f"{r['n_train']} training / {r['n_test']} test rows (independent draws), {r['cfg']['clauses']} clauses, "
           f"T = {r['cfg']['T']}, s = {r['cfg']['s']}, {r['epochs']} epochs, seeds 7, 42, 99, 1234, 2024. "
           "Accuracy = tmu's own predict on test (clean labels). Native≠custom counts clause outputs, votes and "
           "labels on 1,000 test rows after EVERY epoch.\n"]
    rows = []
    rules = []
    for c in r["closed"]:
        if c["rule"] not in rules:
            rules.append(c["rule"])
    for rule in rules:
        cs = [c for c in r["closed"] if c["rule"] == rule and c["cfg"] == r["cfg"]]
        acc = np.array([[e["test_acc"] for e in c["curve"]] for c in cs])
        tr = np.array([[e["train_acc"] for e in c["curve"]] for c in cs])
        mm = sum(e["mismatch_clauses"] + e["mismatch_votes"] + e["mismatch_labels"] for c in cs for e in c["curve"])
        t42 = next(c for c in cs if c["seed"] == 42)["terms_recovered"]
        if t42:
            terms = "; ".join(f"{k}: {v['contains_term']} contain / {v['exact']} exact" for k, v in t42.items()
                              if not k.startswith("_"))
            sound = t42["_sound_positive_clauses"]
        else:
            terms, sound = "(multi-class)", "–"
        rows.append([rule, f"{acc[:, 0].mean():.4f}", f"{acc[:, 1].mean():.4f}", f"{acc[:, 4].mean():.4f}",
                     f"{acc[:, -1].mean():.4f} ± {acc[:, -1].std():.4f}", f"{tr[:, -1].mean():.4f}", mm, terms, sound])
    out.append(table(["rule", "test acc. ep 1", "ep 2", "ep 5", "ep 20 (mean ± sd)", "train acc. ep 20 (noisy labels for noise10)",
                      "native≠custom (all epochs, seeds)", "rule terms in seed-42 positive clauses", "sound positive clauses"],
                     rows))
    one = [c for c in r["closed"] if c["cfg"] != r["cfg"]]
    if one:
        out.append("\nPhase 6's shape (100 clauses, T = 25, s = 5, ONE epoch):\n")
        out.append(table(["rule", "test accuracy after 1 epoch (mean over 5 seeds)"],
                         [[rule, f"{np.mean([c['curve'][0]['test_acc'] for c in one if c['rule'] == rule]):.4f}"]
                          for rule in sorted({c["rule"] for c in one})]))
    out.append("\nOpen-set check (families 0–3 known, family 4 withheld; multi-class TM, 40 clauses, 10 epochs). "
               "\"≠ definition\" counts decisions where Phase 6's calibration code differs from an independent "
               "recomputation of reject ⇔ novelty > θ, θ = k-th largest validation novelty:\n")
    rows = []
    for v in ("new_signature", "overlap"):
        os_ = [o for o in r["open"] if o.get("variant", "new_signature") == v]
        for mech in ("clipped", "unclipped"):
            for rule in ("global", "margin", "classcond"):
                for b in (0.01, 0.05, 0.10):
                    rr = [x for o in os_ for x in o["rows"] if x["mech"] == mech and x["rule"] == rule and x["budget"] == b]
                    if not rr:
                        continue
                    rows.append([v, mech, rule, pct(b, 0), pct(np.mean([x["val_reject"] for x in rr]), 2),
                                 pct(np.mean([x["unknown_recall"] for x in rr])) + " ± " +
                                 pct(np.std([x["unknown_recall"] for x in rr])),
                                 f"{np.mean([x['auroc'] for x in rr]):.3f}",
                                 sum(x["mismatch_vs_definition"] for x in rr)])
    out.append(table(["unknown family", "scores", "rule", "budget %", "validation rejection %",
                      "unknown recall % (5 seeds)", "AUROC", "≠ definition"], rows))
    return "\n".join(out)


# ------------------------------------------------------------------ Task 6.1

def t61():
    r = J("task6_gate_outer.json")
    if not r:
        return ""
    out = ["## T6.1 OpenSATM's Normal gate on the Phase 6 outer test (re-analysis of stored counts)\n",
           "Selected OpenSATM pipeline per held-out family (unrestricted budget), 5% rejection budget, mean over "
           "5 seeds (sd in brackets). Shares of the held-out family's test rows.\n"]
    for ds in ("unsw", "cic"):
        if ds not in r:
            continue
        rows = []
        for u, f in r[ds]["OpenSATM|unrestricted"].items():
            b = f["budgets"].get("0.05")
            if not b:
                continue
            g = lambda k: f"{100 * b[k][0]:.1f} ({100 * b[k][1]:.1f})"
            rows.append([u, b["n_unknown"], g("to_normal"), g("reached"), g("to_known"), g("rejected"),
                         g("recall_among_reached"), g("max_achievable")])
        out.append(f"### {NAMES[ds]}\n")
        out.append(table(["held-out family", "unknown rows", "accepted as Normal by the gate %", "reach stage 2 %",
                          "→ known attack %", "rejected as Unknown %", "recall among rows reaching stage 2 %",
                          "maximum achievable recall %"], rows))
        rows = []
        for u in r[ds]["OpenSATM|unrestricted"]:
            row = [u]
            for s in ("OpenSATM", "TM", "RF", "XGBoost"):
                b = r[ds][f"{s}|unrestricted"].get(u, {}).get("budgets", {}).get("0.05")
                row.append(f"{100 * b['to_normal'][0]:.1f} / {100 * b['rejected'][0]:.1f}" if b else "–")
            rows.append(row)
        out.append("\nUnknown rows labelled Normal / rejected as Unknown (%), every system (5% budget):\n")
        out.append(table(["held-out family", "OpenSATM (gate)", "TM", "RF", "XGBoost"], rows))
        out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ Tasks 8, 9

def t89():
    r = J("task8_9.json")
    if not r:
        return ""
    out = ["## T8. Seeding\n"]
    rows = []
    for ds in ("unsw", "cic"):
        if ds not in r:
            continue
        t = r[ds]["task8"]
        for kind in ("normal_bank", "multiclass"):
            k = t[kind]
            rows.append([NAMES[ds], kind, k["fresh_same_seed_identical"], k["fresh_other_seed_differs"],
                         pct(k["other_seed_label_agreement"]), k["same_process_first_model_identical_to_fresh"],
                         k["same_process_second_model_identical_to_fresh"], k["reused_worker_identical_to_fresh"],
                         pct(k["reused_worker_label_agreement"])])
        rows.append([NAMES[ds], "data sampling (balanced_binary, seed 42 twice / seed 7)",
                     t["sampling_same_seed_identical"], t["sampling_other_seed_differs"], "", "", "", "", ""])
    out.append(table(["dataset", "model", "same seed, two fresh processes: identical", "seed 7 vs 42: differs",
                      "label agreement seed 7 vs 42 %", "first model of a process: identical to fresh",
                      "second model, same process, same seed: identical", "reused pool worker: identical",
                      "label agreement reused worker vs fresh %"], rows))
    out.append("\n## T9. Serialisation: full pipeline reloaded in a fresh process from raw records\n")
    rows = []
    for ds in ("unsw", "cic"):
        if ds not in r:
            continue
        t = r[ds]["task9"]
        for x in t["rows"]:
            rows.append([NAMES[ds], t["fold"], x["arch"], x["mech"], x["rule"], x["n_rows"], x["encoding_mismatch"],
                         x["vote_mismatch"], f"{x['score_max_abs_diff']:.0e}", f"{x['novelty_max_abs_diff']:.0e}",
                         x["decision_mismatch"], x["pickle_bytes"]])
    out.append(table(["dataset", "fold", "architecture", "scores", "rule", "rows", "encodings ≠ stored X_test",
                      "votes ≠", "scores max |Δ|", "novelty max |Δ|", "decisions ≠", "pickle bytes"], rows))
    return "\n".join(out)


def main():
    parts = ["# TM implementation audit: tables\n",
             "Generated by `scripts/75_audit_tables.py` from the raw outputs in `results/audit/`. "
             "Percentages unless stated.\n",
             "Revision 2: T1, T2, T8 and T9 do not depend on the open-set decision code and stand. T6.1 and "
             "D0–D5 were computed with the legacy decision code (score perturbation, `round()` budgets, legacy "
             "class-conditional calibration; see `TM_IMPLEMENTATION_AUDIT.md` A2, A5, A6) and are kept for the "
             "record; the revision-2 tables (section R2 at the end, from `results/audit/r2/R2_TABLES.md`) use "
             "the corrected code and supersede D0–D5 where they overlap.\n"]
    for f in (t1, t2, t61, t89):
        s = f()
        if s:
            parts.append(s)
    extra = HERE / "76_audit_tables_diag.py"
    if extra.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("t76", extra)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        parts.append(m.tables(AUD))
    r2 = AUD / "r2" / "R2_TABLES.md"                 # revision 2 (84_r2_tables.py), headings demoted
    if r2.exists():
        body = r2.read_text().split("\n")
        body = ["#" + l if l.startswith("#") else l for l in body[1:]]
        parts.append("## R2. Revision-2 diagnostic tables (corrected decision code)\n" + "\n".join(body))
    OUT.write_text("\n\n".join(parts) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
