"""
TM implementation audit, revision 2: Markdown tables from the diagnostic
pairs written by 82_r2_diagnostics.py.

Reads results/audit/r2/<ds>/<pair>/{meta,grid,epochs,hp,final}.json (the
repository copy of ~/tm_scratch/audit/r2) and writes
results/audit/r2/R2_TABLES.md. Only finished stages are tabulated; a pair
without final.json appears in the earlier tables only.

Every number is from inner-loop data only: known metrics from the "rep" half
of the known validation rows, pseudo-unknown metrics from the "rep" half of
the held-out family rows; selection used the other halves. No outer test row
is read by 82 or here.

Usage: 84_r2_tables.py [root]   (default: results/audit/r2 in the repository)
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "audit" / "r2"
B = ["0.01", "0.05", "0.10"]
OUT = []


def w(s=""):
    OUT.append(s)


def pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def f3(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.3f}"


def ms(v, f=pct):
    """[mean, sd] -> 'm ± s'"""
    if v is None:
        return "—"
    m, s = v
    return f"{f(m)} ± {f(s)}" if s and np.isfinite(s) and s > 0 else f(m)


def seed_status(s, b):
    """Per-seed status at budget b: 'primary' (selected decision feasible),
    'fallback' (replaced by a validation-selected feasible decision) or
    'failed'. Works for results written before revision 3 (no 'status'
    field: feasible -> primary, infeasible -> failed)."""
    out = {}
    for seed, v in s["per_seed"].items():
        r = v["report"].get(b)
        out[seed] = (r or {}).get("status") or ("primary" if r and r.get("feasible") else "failed")
    return out


def counts(s, b):
    st = list(seed_status(s, b).values())
    return st.count("primary"), st.count("fallback"), st.count("failed"), len(st)


def mark(s, b):
    """'' if every seed used the selected decision; '†' if a seed needed a
    validation-selected fallback; '‡ k/n' if k of n seeds have a result
    (incomplete aggregate)."""
    p, fb, fl, n = counts(s, b)
    if fl:
        return f" ‡ {p + fb}/{n}"
    return " †" if fb else ""


def agg_b(s, b):
    """Mean/SD over every seed with a result (primary or fallback). For
    results written before revision 3 this is recomputed from per_seed with
    np.mean, so a failed seed is never averaged away silently (the cell is
    marked by mark())."""
    a = s["agg"].get(b)
    if a is not None and "n_seeds" in a:
        return a
    R = [v["report"][b] for v in s["per_seed"].values() if v["report"].get(b, {}).get("feasible")]
    keys = set.intersection(*[set(r) for r in R]) if R else set()
    return {k: [float(np.mean([r[k] for r in R])), float(np.std([r[k] for r in R]))] for k in keys
            if isinstance(R[0][k], (int, float)) and not isinstance(R[0][k], bool)}


def closed_stats(s, key="closed_f1"):
    """Closed-set metrics do not depend on the rejection budget: per seed,
    take them from any budget at which the selected decision is feasible
    (all budgets give the same value). Returns ([mean, sd], n_with, n)."""
    vals = []
    for seed, v in s["per_seed"].items():
        for b in B:
            r = v["report"].get(b) or {}
            if (r.get("status") or ("primary" if r.get("feasible") else "failed")) == "primary" and key in r:
                vals.append(r[key])
                break
    n = len(s["per_seed"])
    return ([float(np.mean(vals)), float(np.std(vals))] if vals else None), len(vals), n


def table(head, rows):
    w("| " + " | ".join(head) + " |")
    w("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        w("| " + " | ".join(str(x) for x in r) + " |")
    w()


def load(d, name):
    p = d / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def pairs():
    out = []
    for ds in ("cic", "unsw"):
        for d in sorted((ROOT / ds).glob("*__*")) if (ROOT / ds).exists() else []:
            m = load(d, "meta")
            if m:
                out.append((ds, d, m))
    return out


def tag(ds, m):
    return f"{ds.upper()} {m['pair'][0]}–{m['pair'][1]}"


def dec_s(d):
    return "/".join(d) if d else "—"


# ----------------------------------------------------------------------------

def sec_pairs(P):
    w("## R2.0 Diagnostic pairs")
    w()
    if P:
        w(load(P[0][1], "grid")["pair_rule"] if load(P[0][1], "grid") else "")
        w()
    rows = []
    for ds, d, m in P:
        st = [s for s in ("grid", "epochs", "hp", "final") if (d / f"{s}.json").exists()]
        rows.append([tag(ds, m), m["n_fit"], m["n_val"], m["n_cap"],
                     ", ".join(f"{k}: {v}" for k, v in m["n_pu"].items()), ", ".join(st)])
    table(["pair", "fit rows", "val rows", "capped rows", "pseudo-unknown rows", "stages finished"], rows)


def sec_perturbation(P):
    w("## R2.1 Task 3: effect of the legacy score perturbation (same trained models)")
    w()
    w("A = corrected (original scores, corrected calibrators); B = Phase 6's jittered scores with corrected "
      "calibrators; C = Phase 6 exactly (jittered scores, legacy calibrators). Phase 6's layout: calibration "
      "on the whole known validation array at 5%. Shares of rows whose decision differs; mean and maximum over "
      "every grid configuration of the pair (24 TM configurations: 8 bank and 4 mc grid points, two sampling "
      "variants). 'order dep.' = share of pseudo-unknown decisions of C that change when the pseudo-unknown "
      "array is permuted (the jitter is drawn per array position).")
    w()
    rows = []
    for ds, d, m in P:
        g = load(d, "grid")
        if not g:
            continue
        agg = {}
        for c in g["configs"]:
            q = (c.get("quantify") or {}).get("perturbation") or {}
            for k, e in q.items():
                if k.startswith("_"):
                    continue
                mech, arch, rule = k.split("|")
                a = agg.setdefault((c["track"], mech, arch, rule), {})
                a.setdefault("_n", []).append(1)
                a.setdefault("_infA", []).append(int(e.get("feasible_A") is False))
                a.setdefault("_infB", []).append(int(e.get("feasible_B") is False))
                for f in ("closed_diff_AB_val", "unk_diff_AB_val", "unk_diff_AB_pu", "unk_diff_AC_pu",
                          "legacy_order_dependence_pu", "class_tie_val", "known_rej_A", "known_rej_C"):
                    if e.get(f) is not None:
                        a.setdefault(f, []).append(e[f])
        for (tr, mech, arch, rule), a in sorted(agg.items()):
            if mech == "clipped" and rule == "margin":
                pass
            mm = lambda f: (f"{pct(np.mean(a[f]), 2)} / {pct(np.max(a[f]), 2)}" if f in a else "—")
            rows.append([tag(ds, m), tr, f"{mech}/{arch}/{rule}", mm("class_tie_val"), mm("closed_diff_AB_val"),
                         mm("unk_diff_AB_val"), mm("unk_diff_AB_pu"), mm("unk_diff_AC_pu"),
                         mm("legacy_order_dependence_pu"),
                         f"{pct(np.mean(a.get('known_rej_A', [np.nan])), 2)} / "
                         f"{pct(np.mean(a.get('known_rej_C', [np.nan])), 2)}",
                         f"{len(a.get('unk_diff_AB_pu', []))}/{len(a['_n'])} (A inf. {sum(a['_infA'])}, "
                         f"B inf. {sum(a['_infB'])})"])
    table(["pair", "track", "mech/arch/rule", "class ties (val) mean/max %", "closed class changed (val) %",
           "Unknown decision changed A↔B (val) %", "A↔B (pseudo-unk.) %", "A↔C (pseudo-unk.) %",
           "order dep. of C %", "known rej. A / C %", "configs compared / total"], rows)
    w("Unknown-decision columns and 'known rej.' are computed only over configurations whose corrected "
      "calibration is feasible (A and B; Phase 6's legacy calibrator C never reports infeasibility). The last "
      "column gives how many configurations entered those means and how many were infeasible under A or B; "
      "class-tie and closed-class columns use every configuration.")
    w()


def sec_zcal(P):
    w("## R2.2 Task 4: legacy vs corrected standardisation (zcal)")
    w()
    w("Legacy: location/scale from the jittered validation scores, scale floor 1e-6; corrected: from the "
      "unperturbed cal rows, scale floor of one vote. Both on the same models; same corrected calibrators. "
      "Parameters and z differences: mean over grid configurations; 'floored' = columns whose own-class SD "
      "was below one vote (count over all configurations / columns).")
    w()
    rows = []
    for ds, d, m in P:
        g = load(d, "grid")
        if not g:
            continue
        for tr in ("mc", "banks"):
            Z = [c["quantify"]["perturbation"]["_zcal"] for c in g["configs"]
                 if c["track"] == tr and c.get("quantify")]
            if not Z:
                continue
            fl = sum(sum(z["sd_floored"]) for z in Z)
            ncol = sum(len(z["sd_floored"]) for z in Z)
            minsd = min(min(z["raw_sd_own"]) for z in Z)
            rows.append([tag(ds, m), tr, f"{fl}/{ncol}", f"{minsd:.3g}",
                         f"{np.max([z['max_abs_dz'] for z in Z]):.2e}",
                         f"{np.mean([z['margin_median_legacy'] for z in Z]):.4f} → "
                         f"{np.mean([z['margin_median_corrected'] for z in Z]):.4f}",
                         f"{pct(np.mean([z['zero_margin_share_legacy'] for z in Z]), 2)} → "
                         f"{pct(np.mean([z['zero_margin_share_corrected'] for z in Z]), 2)}"])
    table(["pair", "track", "SD floored", "smallest own-class SD (votes)", "max |Δz|",
           "median top-2 margin legacy → corrected", "zero-margin share legacy → corrected %"], rows)
    w("Pseudo-unknown metrics with legacy vs corrected zcal (same models and calibrators), mean over grid "
      "configurations; Δ = corrected − legacy, in percentage points (AUROC in absolute units). "
      "'max |Δ|' is the largest absolute difference over configurations.")
    w()
    rows = []
    for ds, d, m in P:
        g = load(d, "grid")
        if not g:
            continue
        agg = {}
        for c in g["configs"]:
            z = (c.get("quantify") or {}).get("zcal_compare") or {}
            for k, e in z.items():
                tg, arch, rule, b = k.split("|")
                if tg != "corrected":
                    continue
                a = agg.setdefault((c["track"], arch, rule, b), {})
                a.setdefault("_n", []).append(1)
                L = z.get(f"legacy|{arch}|{rule}|{b}")
                if not e.get("feasible") or not L or not L.get("feasible"):
                    continue
                for f in ("pu_recall", "pu_precision", "auroc", "katk_f1"):
                    a.setdefault(f, []).append(e[f] - L[f])
                a.setdefault("rec_c", []).append(e["pu_recall"])
        for (tr, arch, rule, b), a in sorted(agg.items()):
            if b != "0.05":
                continue
            nn = f"{len(a.get('rec_c', []))}/{len(a['_n'])}"
            if "rec_c" not in a:
                rows.append([tag(ds, m), tr, f"{arch}/{rule}", "none feasible", "", "", "", "", nn])
                continue
            rows.append([tag(ds, m), tr, f"{arch}/{rule}", pct(np.mean(a["rec_c"])),
                         *[f"{100 * np.mean(a[f]):+.3f} (max {100 * np.max(np.abs(a[f])):.3f})"
                           for f in ("pu_recall", "pu_precision", "katk_f1")],
                         f"{np.mean(a['auroc']):+.5f} (max {np.max(np.abs(a['auroc'])):.5f})", nn])
    table(["pair", "track", "arch/rule (5%)", "pseudo-unk. recall corrected %", "Δ recall pp",
           "Δ precision pp", "Δ known-attack F1 pp", "Δ AUROC", "configs compared / total"], rows)
    w("Only configurations whose calibration is feasible under both the legacy and corrected zcal enter the "
      "means; the last column gives how many did.")
    w()


def sec_bankscale(P):
    w("## R2.3 Task 5: comparability of the independently trained banks")
    w()
    w("Unclipped bank margins on the cal half for the selected bank configuration (grid stage): own-class "
      "('pos') and other-class ('neg') rows; achievable range = sums of negative / positive clause weights; "
      "'sat' = share of rows with either bank sum beyond ±T.")
    w()
    rows = []
    for ds, d, m in P:
        g = load(d, "grid")
        if not g:
            continue
        s = g["selected"]["banks"]
        c = next(c for c in g["configs"] if c["track"] == "banks" and c["st"] == s["st"] and c["ci"] == s["ci"])
        names = m["names"]
        for b in c.get("bank_scale") or []:
            rows.append([tag(ds, m), f"{s['st']} {s['cfg']['clauses']}/{s['cfg']['T']}", names[b["class"]],
                         b["n_pos"], f"{b['pos_mean']:.1f} ± {b['pos_sd']:.1f}" if b["pos_mean"] is not None else "—",
                         f"{b['neg_mean']:.1f} ± {b['neg_sd']:.1f}",
                         f"[{b['range'][0]:.0f}, {b['range'][1]:.0f}]", pct(b["sat_share"])])
    table(["pair", "config", "bank", "own rows (cal)", "own margin mean ± sd", "other margin mean ± sd",
           "achievable range", "sat %"], rows)
    w("Best decision per score mechanism (bank models of the selected configuration; selection-half J at 5% "
      "decides the rule; reported: rep half at 5%). Platt and range are fitted on cal rows of known classes "
      "only, so no held-out family is used.")
    w()
    rows = []
    for ds, d, m in P:
        g = load(d, "grid")
        if not g:
            continue
        s = g["selected"]["banks"]
        c = next(c for c in g["configs"] if c["track"] == "banks" and c["st"] == s["st"] and c["ci"] == s["ci"])
        for arch in ("two_stage", "single_banks"):
            for mech in ("clipped", "unclipped", "zcal", "range", "platt"):
                R = [r for r in c["rows"] if r["mech"] == mech and r["arch"] == arch]
                bad = {r["rule"] for r in R if not r["feasible"]}
                cand = {}
                for r in R:
                    if r["half"] == "sel" and r["budget"] == 0.05 and r["rule"] not in bad:
                        cand[r["rule"]] = r["J"]
                if not cand:
                    rows.append([tag(ds, m), arch, mech, "none feasible", "", "", "", ""])
                    continue
                rule = max(cand, key=lambda k: cand[k])
                rep = next(r for r in R if r["rule"] == rule and r["half"] == "rep" and r["budget"] == 0.05)
                rows.append([tag(ds, m), arch, mech, rule, f3(cand[rule]), pct(rep["pu_recall"]),
                             pct(rep["pu_precision"]), f3(rep["auroc"])])
    table(["pair", "arch", "score", "best rule", "J_sel", "pseudo-unk. recall % (rep)", "precision %",
           "AUROC"], rows)


def sec_epochs(P):
    w("## R2.4 Task 6: epochs (configured epochs now run; state carried between epochs)")
    w()
    rows = []
    for ds, d, m in P:
        e = load(d, "epochs")
        if not e:
            continue
        for tr, v in e["tracks"].items():
            curve = ", ".join(f"{ep}:{J:.3f}" for ep, J in v["curve_J_sel"])
            t = {p["epoch"]: p["train_s"] for p in v["per_epoch"]}
            rows.append([tag(ds, m), tr, f"{v['st']} {v['cfg']['clauses']}/{v['cfg']['T']}", dec_s(v["decision"]),
                         curve, v["best_epoch"], f"{t.get(1, float('nan')):.0f} / {t.get(max(t), float('nan')):.0f}"])
    if rows:
        w(load(P[0][1], "epochs")["stop_rule"] if load(P[0][1], "epochs") else "")
        w()
    table(["pair", "track", "config", "decision (fixed)", "J_sel by epoch", "epoch kept",
           "train s at 1 / last epoch"], rows)


def sec_hp(P):
    w("## R2.5 Task 8: hyperparameter search (coordinate search on the inner pair)")
    w()
    w("Order: specificity s ∈ {2, 5, 10, 15} → weighted clauses → clauses × T (T = 5% or 25% of clauses). Each "
      "candidate trained once (seed 42) with checkpoints {1, 2, E, min(2E, 20)}, E = the epoch-stage optimum "
      "(listed per track); best epoch and decision re-selected per candidate (selection-half J at 5%).")
    w()
    rows = []
    for ds, d, m in P:
        h = load(d, "hp")
        if not h:
            continue
        for tr, v in h["tracks"].items():
            for st in v["steps"]:
                rows.append([tag(ds, m), tr, st["step"],
                             "; ".join(f"{_cfg(r['cfg'])} → {f3(r['J_sel'])}" for r in st["results"])])
            rows.append([tag(ds, m), tr, "checkpoints", ", ".join(str(c) for c in v["checkpoints"])])
            rows.append([tag(ds, m), tr, "**selected**",
                         f"{_cfg(v['selected']['cfg'])} J_sel {f3(v['selected']['J_sel'])}, "
                         f"epoch {v['selected']['best_epoch']}, {dec_s(v['selected']['decision'])}"])
    table(["pair", "track", "step", "candidates → J_sel"], rows)


def _cfg(c):
    s = f"{c.get('clauses')}/{c.get('T')} s={c.get('s')}"
    if "weighted" in c:
        s += " w" if c["weighted"] else " u"
    return s


SYS_ORDER = ["TM_mc_single", "TM_banks_single", "OpenSATM_two_stage", "TM_banks_best_mechanism", "RF_boolean",
             "XGB_boolean", "RF_continuous", "XGB_continuous"]


def sec_final(P):
    w("## R2.6 Task 10: controlled comparison on the inner pairs (3 seeds: 7, 42, 99)")
    w()
    w("'m' = matched training data: every model fitted on the same balanced sample S_bal (≤ 10,000 distinct "
      "capped rows per known class, randomly oversampled to exactly 10,000; indices in S_bal_cap_pos.npy / "
      "S_bal_fit_idx.npy), same Boolean features for TM and *_boolean trees (the continuous trees use the same "
      "rows' raw features), no class weights, same partitions, same selection rule (selection-half J at 5%, "
      "decisions infeasible at any budget excluded) and the same strict budget definition. Configurations: the "
      "TM ones from the hyperparameter stage, the tree ones from the grid stage. Mean ± SD over seeds; known "
      "metrics on the rep half of known validation rows, pseudo-unknown metrics mean over the two directions "
      "(rep half).")
    w()
    w("**Infeasible calibrations (revision 3).** The decision is selected on seed 42. If it is infeasible for "
      "another seed at some budget, that seed is not dropped: it uses the best decision feasible at that budget, "
      "chosen on the same seed's selection half only (validation data), and the cell is marked **†**. If no "
      "decision is feasible the seed has no result and the cell is marked **‡ k/n** (k of n seeds; incomplete "
      "aggregate). The column 'seeds primary/fallback/failed' gives the counts for every system and budget; "
      "`final.json` also holds the means over primary seeds only (`agg[b].primary_only`). Closed-set metrics do "
      "not depend on the budget and are taken from a budget at which the selected decision is feasible, so every "
      "seed enters them.")
    w()
    w("### Closed-set (no rejection)")
    w()
    rows = []
    for ds, d, m in P:
        f = load(d, "final")
        if not f:
            continue
        for name in SYS_ORDER:
            s = f["systems"].get(f"m|{name}")
            if not s:
                continue
            a = s["agg"]
            nat = a.get("native")
            cf, k, n = closed_stats(s)
            c05 = agg_b(s, "0.05")
            rows.append([tag(ds, m), name, ms(cf, f3) + ("" if k == n else f" ‡ {k}/{n}"),
                         ms(nat["closed_f1"], f3) if nat else "—",
                         pct(nat["agreement_with_custom_argmax"][0], 2) if nat else "—",
                         ms(c05.get("class_tie"), lambda x: pct(x, 2)),
                         ms(c05.get("sat_known")) if "sat_known" in c05 else "—",
                         f"{a['size_compact'] / 1024:.1f}", f"{a['train_s']:.1f}"])
    table(["pair", "system", "closed-set macro F1 (known classes)", "native tmu predict F1",
           "native = custom argmax %", "class-tie rows %", "saturated rows %", "size KB", "train s"], rows)
    w("### Open-set (budget = share of known cal rows that may be rejected; 'actual rej.' is measured on the "
      "unseen rep half)")
    w()
    for b in B:
        w(f"**Budget {float(b):.0%}**")
        w()
        rows = []
        for ds, d, m in P:
            f = load(d, "final")
            if not f:
                continue
            for name in SYS_ORDER:
                s = f["systems"].get(f"m|{name}")
                if not s:
                    continue
                a = agg_b(s, b)
                p_, fb_, fl_, n_ = counts(s, b)
                tied = a.get("thr_tied_cal")
                kmax = a.get("thr_kmax")
                rows.append([tag(ds, m), name, dec_s(s["decision"]), ms(a["pu_recall"]), ms(a["pu_precision"]),
                             ms(a["pu_f1"]), ms(a["katk_f1"], f3), ms(a["auroc"], f3), ms(a["auprc"], f3),
                             ms(a["known_rej"], lambda x: pct(x, 2)), ms(a["normal_fa"], lambda x: pct(x, 2)),
                             ms(a["pu_to_normal"]),
                             f"{tied[0]:.0f}/{kmax[0]:.0f}" if tied and kmax else "—",
                             f"{p_}/{fb_}/{fl_}" + mark(s, b)])
        table(["pair", "system", "decision", "unknown recall %", "precision %", "F1 %", "known-attack F1",
               "AUROC", "AUPRC", "actual known rej. %", "Normal FA %", "unknowns → Normal %",
               "threshold ties / kmax (cal)", "seeds primary/fallback/failed"], rows)


def sec_matched(P):
    w("## R2.7 Task 7: matched vs model-specific training data (5% budget)")
    w()
    w("'p' = model-specific: each model on the data its own grid search preferred (TM: SMOTE or none per the "
      "grid/hp stage; trees: class-weighted fit on the capped rows), 3 seeds. 'm' as in R2.6.")
    w()
    rows = []
    for ds, d, m in P:
        f = load(d, "final")
        if not f:
            continue
        for name in SYS_ORDER:
            sm, sp = f["systems"].get(f"m|{name}"), f["systems"].get(f"p|{name}")
            if not sm or not sp:
                continue
            am, ap = agg_b(sm, "0.05"), agg_b(sp, "0.05")
            km, kp = mark(sm, "0.05"), mark(sp, "0.05")
            cm, cp = closed_stats(sm), closed_stats(sp)
            cl = lambda c: ms(c[0], f3) + ("" if c[1] == c[2] else f" ‡ {c[1]}/{c[2]}")
            rows.append([tag(ds, m), name, cl(cm), cl(cp), ms(am.get("pu_recall")) + km,
                         ms(ap.get("pu_recall")) + kp, ms(am.get("pu_precision")) + km,
                         ms(ap.get("pu_precision")) + kp, ms(am.get("auroc"), f3) + km, ms(ap.get("auroc"), f3) + kp])
    table(["pair", "system", "closed F1 m", "closed F1 p", "unk. recall m %", "unk. recall p %", "precision m %",
           "precision p %", "AUROC m", "AUROC p"], rows)


def sec_bool(P):
    w("## R2.8 Task 8: Boolean vs continuous features (trees, matched data, 5% budget)")
    w()
    rows = []
    for ds, d, m in P:
        f = load(d, "final")
        if not f:
            continue
        for mdl in ("RF", "XGB"):
            for v in ("m", "p"):
                sb, sc = f["systems"].get(f"{v}|{mdl}_boolean"), f["systems"].get(f"{v}|{mdl}_continuous")
                if not sb or not sc:
                    continue
                ab, ac = agg_b(sb, "0.05"), agg_b(sc, "0.05")
                kb, kc = mark(sb, "0.05"), mark(sc, "0.05")
                rows.append([tag(ds, m), mdl, v, ms(closed_stats(sb)[0], f3), ms(closed_stats(sc)[0], f3),
                             ms(ab.get("pu_recall")) + kb, ms(ac.get("pu_recall")) + kc,
                             ms(ab.get("auroc"), f3) + kb, ms(ac.get("auroc"), f3) + kc])
    table(["pair", "model", "data", "closed F1 Boolean", "closed F1 continuous", "unk. recall Boolean %",
           "unk. recall continuous %", "AUROC Boolean", "AUROC continuous"], rows)


ARCH_NAMES = {"two_stage": "gate first (Phase 6)", "gate:reject_then_gate": "rejection before Normal decision",
              "gate:independent": "rejection independent of gate", "gate:combined": "combined normality/typicality",
              "gate:branch": "per-branch rejection", "single_banks": "single-stage banks",
              "single_mc": "single-stage mc"}


def sec_mech(P):
    w("## R2.9 Task 9: decision mechanisms on the same models (seed 42, matched data)")
    w()
    w("One bank model set (and one mc model) per pair; every mechanism calibrated jointly (one budget on all "
      "known cal rows predicted Unknown). Rule and score per mechanism chosen by selection-half J at 5%; "
      "reported on the rep halves.")
    w()
    for b in B:
        w(f"**Budget {float(b):.0%}**")
        w()
        rows = []
        for ds, d, m in P:
            f = load(d, "final")
            if not f:
                continue
            for arch, v in f["mechanisms"].items():
                r = (v.get("report") or {}).get(b)
                if not r:
                    rows.append([tag(ds, m), ARCH_NAMES.get(arch, arch), "none feasible"] + [""] * 7)
                    continue
                rows.append([tag(ds, m), ARCH_NAMES.get(arch, arch), dec_s(v["decision"]), pct(r["pu_recall"]),
                             pct(r["pu_precision"]), f3(r["katk_f1"]), pct(r["normal_fa"], 2),
                             pct(r["pu_to_normal"]), pct(r["known_rej"], 2), f3(r["auroc"])])
        table(["pair", "mechanism", "score/arch/rule", "unknown recall %", "precision %", "known-attack F1",
               "Normal FA %", "unknowns → Normal %", "actual known rej. %", "AUROC"], rows)


def _val(s, metric):
    if metric == "closed_f1":
        c = closed_stats(s)[0]
        return c[0] if c else np.nan
    return agg_b(s, "0.05").get(metric, [np.nan])[0]


def sec_summary(P):
    w("## R2.10 Cross-pair summary")
    w()
    w("Task 3 (perturbation), pooled over every pair and grid configuration: mean / maximum share of "
      "pseudo-unknown rows whose Unknown decision differs between the corrected code (A) and Phase 6's "
      "perturbed scores (B: corrected calibrators; C: legacy calibrators), the order dependence of C, and "
      "the share of validation rows with a class tie.")
    w()
    agg = {}
    for ds, d, m in P:
        g = load(d, "grid")
        if not g:
            continue
        for c in g["configs"]:
            for k, e in ((c.get("quantify") or {}).get("perturbation") or {}).items():
                if k.startswith("_"):
                    continue
                mech = k.split("|")[0]
                a = agg.setdefault((c["track"], mech), {})
                a.setdefault("_n", []).append(1)
                for f in ("unk_diff_AB_pu", "unk_diff_AC_pu", "legacy_order_dependence_pu", "class_tie_val",
                          "closed_diff_AB_val"):
                    if e.get(f) is not None:
                        a.setdefault(f, []).append(e[f])
    rows = []
    for (tr, mech), a in sorted(agg.items()):
        mm = lambda f: f"{pct(np.mean(a[f]), 2)} / {pct(np.max(a[f]), 2)}" if f in a else "—"
        rows.append([tr, mech, f"{len(a.get('unk_diff_AB_pu', []))}/{len(a['_n'])}", mm("class_tie_val"), mm("closed_diff_AB_val"),
                     mm("unk_diff_AB_pu"), mm("unk_diff_AC_pu"), mm("legacy_order_dependence_pu")])
    table(["track", "score", "evaluations compared / total (rest: corrected calibration infeasible)",
           "class ties (val) %", "closed class changed (val) %",
           "Unknown changed A↔B %", "Unknown changed A↔C %", "order dependence of C %"], rows)
    w("Task 10, matched data, 5% budget: each system's result per pair (mean over 3 seeds) and the mean over "
      "pairs. 'rank' = mean rank over pairs by unknown recall (1 = best of the 8 systems).")
    w()
    for metric, f, lab in (("pu_recall", pct, "unknown recall %"), ("auroc", f3, "AUROC"),
                           ("katk_f1", f3, "known-attack F1"), ("closed_f1", f3, "closed-set F1")):
        fin = [(ds, m, load(d, "final")) for ds, d, m in P if (d / "final.json").exists()]
        if not fin:
            return
        head = ["system"] + [tag(ds, m) for ds, m, _ in fin] + ["mean"] + (["rank"] if metric == "pu_recall" else [])
        ranks = {n: [] for n in SYS_ORDER}
        for ds, m, F in fin:
            vals = {n: _val(F["systems"][f"m|{n}"], metric) for n in SYS_ORDER if f"m|{n}" in F["systems"]}
            vals = {n: x for n, x in vals.items() if np.isfinite(x)}
            order = sorted(vals, key=lambda n: -vals[n])
            for n in vals:
                ranks[n].append(order.index(n) + 1)
        rows = []
        for n in SYS_ORDER:
            sy = [F["systems"].get(f"m|{n}") for _, _, F in fin]
            v = [_val(x, metric) if x else np.nan for x in sy]
            r = [n] + [f(x) + (mark(y, "0.05") if y and metric != "closed_f1" else "") for x, y in zip(v, sy)]
            ok = [x for x in v if np.isfinite(x)]
            r.append(f(np.mean(ok)) + ("" if len(ok) == len(v) else f" ‡ {len(ok)}/{len(v)} pairs"))
            if metric == "pu_recall":
                r.append(f"{np.mean(ranks[n]):.1f}" if ranks[n] else "—")
            rows.append(r)
        w(f"**{lab}**")
        w()
        table(head, rows)


def main():
    P = pairs()
    w("# Revision-2 diagnostic tables")
    w()
    w(f"Generated by `scripts/84_r2_tables.py` from `results/audit/r2/`. Pairs present: "
      f"{', '.join(tag(ds, m) for ds, _, m in P)}. Percentages unless stated; '—' = not applicable or "
      "infeasible.")
    w()
    for f in (sec_pairs, sec_perturbation, sec_zcal, sec_bankscale, sec_epochs, sec_hp, sec_final, sec_matched,
              sec_bool, sec_mech, sec_summary):
        f(P)
    out = ROOT / "R2_TABLES.md"
    out.write_text("\n".join(OUT) + "\n")
    print(f"wrote {out} ({len(OUT)} lines, {len(P)} pairs)")


if __name__ == "__main__":
    main()
