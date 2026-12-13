"""
TM implementation audit, Task 1: native tmu inference vs the custom NumPy
inference (tm_fast) vs an independent reference (tm_reference), on
representative models trained on real data from both datasets.

Models per dataset (Phase 6 shapes; 1000 clauses, T = 250, s = 5, 3 epochs):
  * one-vs-rest bank set: the Normal-vs-attack bank and one bank per known
    attack family, each on a balanced sample of <= 10,000 positives
    (banks.balanced_binary, as Phase 6); unweighted AND weighted clauses
  * multi-class TM on <= 5,000 rows per known class; unweighted AND weighted

Data: 09 / 40's "none" arrays with one family withheld (UNSW-NB15: DoS,
CICIDS2017: PortScan). Evaluation rows: a stratified sample of the known
validation rows (calibration) plus up to 1,500 validation-period rows of the
withheld family (pseudo-unknowns). Outer test rows are not used.

Native quantities come from tmu itself, inside the training process (a
TMClassifier cannot be pickled):
  clause activations  ClauseBank.calculate_clause_outputs_predict, both with
                      tmu's default incremental evaluator and with
                      incremental=False (the plain C evaluator)
  unclipped votes     weights . native clause outputs, int32, exactly the
                      expression inside TMClassifier.predict
  clipped scores      the same, clipped to [-T, T]
  labels              TMClassifier.predict
Margins, normalised scores, score mechanisms (51.mech_scores), thresholds
and Unknown decisions (18 Calibrated two-stage, 24 SingleStage single-stage,
51 RelCal / RelSingle) are then computed from native and from custom votes
with identical code, and compared.

Acceptance: integer quantities and decisions identical; floats within 1e-9.

Writes ~/tm_scratch/audit/task1_inference.json
Usage: 70_audit_inference.py [unsw|cic|both]
"""
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banks  # noqa: E402
import tm_fast  # noqa: E402
import tm_reference as R  # noqa: E402

SCRATCH = Path.home() / "tm_scratch"
OUT = SCRATCH / "audit"
DATA = {"unsw": SCRATCH / "data_v2" / "openset_medium_dos_none",
        "cic": SCRATCH / "data_cic" / "openset_medium_portscan_none"}
SEED = 42
CFG = {"clauses": 1000, "T": 250, "s": 5.0}
EPOCHS = 3
BANK_MAX_POS = 10000
MC_PER_CLASS = 5000
VAL_PER_CLASS, VAL_NORMAL, N_UNK = 600, 2500, 1500
TOL = 1e-9


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def native_eval(tm, X):
    """Native clause outputs (both evaluators), votes and labels."""
    X = np.ascontiguousarray(X, dtype=np.uint32)
    enc = tm.clause_banks[0].prepare_X(X)
    inc_out, plain_out, votes = [], [], []
    for i in range(tm.number_of_classes):
        cb = tm.clause_banks[i]
        cb.incremental = True
        cb.incremental_clause_evaluation_initialized = False
        a = np.array([np.asarray(cb.calculate_clause_outputs_predict(enc, e)).copy()
                      for e in range(len(X))]) > 0
        cb.incremental = False
        b = np.array([np.asarray(cb.calculate_clause_outputs_predict(enc, e)).copy()
                      for e in range(len(X))]) > 0
        cb.incremental = True
        w = tm.weight_banks[i].get_weights()
        votes.append(np.array([np.dot(w, a[e].astype(np.uint32)).astype(np.int32)
                               for e in range(len(X))]))
        inc_out.append(a)
        plain_out.append(b)
    return inc_out, plain_out, np.stack(votes, 1), np.asarray(tm.predict(X))


def worker(job):
    from tmu.tsetlin_machine import TMClassifier
    name, X, y, weighted, X_eval = job
    np.random.seed(SEED)
    t0 = time.perf_counter()
    tm = TMClassifier(number_of_clauses=CFG["clauses"], T=CFG["T"], s=CFG["s"],
                      weighted_clauses=weighted)
    X = np.ascontiguousarray(X, dtype=np.uint32)
    for _ in range(EPOCHS):
        tm.fit(X, y.astype(np.uint32))
    t_train = time.perf_counter() - t0
    model = tm_fast.extract_tm(tm)
    ref = R.extract(tm)
    acc = [R.accessor_check(tm, i) for i in range(tm.number_of_classes)]
    inc_out, plain_out, nvotes, npred = native_eval(tm, X_eval)
    ref_out = [R.clause_outputs(ref, X_eval, i) for i in range(len(ref["include"]))]
    fast_out = [tm_fast.clause_outputs(model, X_eval, i) for i in range(len(model["include"]))]
    cls_rows = []
    for i in range(len(inc_out)):
        cls_rows.append({
            "class": i,
            "native_incremental_vs_plain": int((inc_out[i] != plain_out[i]).sum()),
            "custom_vs_native": int((fast_out[i] != inc_out[i]).sum()),
            "reference_vs_native": int((ref_out[i] != inc_out[i]).sum()),
            "include_custom_vs_reference": int((model["include"][i] != ref["include"][i]).sum()),
            "weights_custom_vs_native": int((model["weights"][i] != np.asarray(
                tm.weight_banks[i].get_weights())).sum()),
            "accessor_state_mismatch": acc[i][0], "accessor_action_mismatch": acc[i][1],
            "n_clauses": int(model["include"][i].shape[0]),
            "n_nonempty": int(model["include"][i].any(1).sum()),
            "mean_literals_nonempty": float(model["include"][i][model["include"][i].any(1)].sum(1).mean())
            if model["include"][i].any() else 0.0,
            "weight_min": int(model["weights"][i].min()), "weight_max": int(model["weights"][i].max()),
            "n_weight_zero": int((model["weights"][i] == 0).sum()),
            "polarity_sign_matches_half": bool(
                (np.sign(model["weights"][i][:CFG["clauses"] // 2]) > 0).all()
                and (np.sign(model["weights"][i][CFG["clauses"] // 2:]) < 0).all()),
            "fires_rate_eval": float(inc_out[i].mean()),
            "n_empty_firing_native": int(inc_out[i][:, ~model["include"][i].any(1)].sum()),
        })
    return name, {"model": model, "ref_votes": R.votes(ref, X_eval), "native_votes": nvotes,
                  "ref_nonempty": [inc.any(1) for inc in ref["include"]],
                  "native_pred": npred, "classes": cls_rows, "train_s": t_train,
                  "n_train": int(len(y))}


def load(ds):
    d = DATA[ds]
    meta = json.load(open(d / "meta.json"))
    Xf, yf = np.load(d / "X_fit.npy"), np.load(d / "y_fit.npy").astype(np.int64)
    Xv, yv = np.load(d / "X_val.npy", mmap_mode="r"), np.load(d / "y_val.npy").astype(np.int64)
    Xh = np.load(d / "X_val_heldout.npy", mmap_mode="r")
    ni = meta["all_class_names"].index("Normal")
    rng = np.random.default_rng(0)
    keep = []
    for c in np.unique(yv):
        idx = np.flatnonzero(yv == c)
        cap = VAL_NORMAL if c == ni else VAL_PER_CLASS
        keep.append(rng.choice(idx, min(cap, len(idx)), replace=False))
    keep = np.sort(np.concatenate(keep))
    hu = rng.choice(len(Xh), min(N_UNK, len(Xh)), replace=False)
    return meta, ni, Xf, yf, np.asarray(Xv[keep]), yv[keep], np.asarray(Xh[np.sort(hu)])


def compare_votes(native, custom, T):
    out = {"unclipped_mismatch": int((native != custom).sum()),
           "clipped_mismatch": int((np.clip(native, -T, T) != np.clip(custom, -T, T)).sum())}
    return out


def decisions(n51, kind, vv_n, vv_c, vh_n, vh_c, T, y_val, ni, fams, classes):
    """Run every score mechanism / rule / budget on native and custom votes
    with identical code; count any difference in scores, thresholds or
    decisions."""
    UNK = n51.UNK
    if kind == "banks":
        own = [y_val == ni] + [y_val == c for c in fams]
    else:
        own = [y_val == c for c in classes]
    mn = n51.mech_scores(vv_n, [vh_n], T, y_val, own)
    mc = n51.mech_scores(vv_c, [vh_c], T, y_val, own)
    # normalised scores (Phase 6 Task 2 family): vote / attainable |vote|
    res = {"score_max_abs_diff": {}, "decision_mismatch": 0, "threshold_max_abs_diff": 0.0,
           "n_decisions": 0, "rows": []}
    for mech in mn:
        a, b = mn[mech], mc[mech]
        d = max(float(np.abs(a[0] - b[0]).max()), float(np.abs(a[1][0] - b[1][0]).max()))
        res["score_max_abs_diff"][mech] = d
    for mech in mn:
        (vs_n, (hs_n,)), (vs_c, (hs_c,)) = mn[mech], mc[mech]
        rules = ["global", "classcond", "margin"] + (["relmargin"] if mech == "unclipped" else [])
        for rule in rules:
            rr = "margin" if rule == "relmargin" else rule
            archs = ["two_stage", "single_banks"] if kind == "banks" else ["single_mc"]
            for arch in archs:
                for b in n51.BUDGETS:
                    outs = []
                    for vs, hs in ((vs_n, hs_n), (vs_c, hs_c)):
                        if arch == "two_stage":
                            r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": list(fams),
                                 "meta": {"normal_idx": ni, "unknown_label": UNK}}
                            cal = (n51.RelCal if rule == "relmargin" else n51.ev.Calibrated)(r)
                            thr = cal.calibrate(rr, b)
                            vp, vn = cal.predict(rr, vs[:, 0], vs[:, 1:], thr)
                            hp, hn = cal.predict(rr, hs[:, 0], hs[:, 1:], thr)
                        else:
                            cl = ([ni] + list(fams)) if arch == "single_banks" else classes
                            sg = (n51.RelSingle if rule == "relmargin" else n51.ss.SingleStage)(cl, vs, y_val, UNK)
                            thr = sg.calibrate(rr, b)
                            vp, vn = sg.predict(rr, vs, thr)
                            hp, hn = sg.predict(rr, hs, thr)
                        tv = [v for k, v in sorted(thr.items()) if isinstance(v, (int, float))]
                        if "tau" in thr:
                            tv += list(np.ravel(thr["tau"]))
                        if "tau_k" in thr:
                            tv += [thr["tau_k"][k] for k in sorted(thr["tau_k"])]
                        outs.append((vp, hp, vn, hn, np.array(tv, np.float64)))
                    (vp1, hp1, vn1, hn1, t1), (vp2, hp2, vn2, hn2, t2) = outs
                    dm = int((vp1 != vp2).sum() + (hp1 != hp2).sum())
                    td = float(np.abs(t1 - t2).max()) if len(t1) else 0.0
                    nd = float(max(np.abs(vn1 - vn2).max(), np.abs(hn1 - hn2).max()))
                    res["decision_mismatch"] += dm
                    res["threshold_max_abs_diff"] = max(res["threshold_max_abs_diff"], td)
                    res["n_decisions"] += len(vp1) + len(hp1)
                    res["rows"].append({"mech": mech, "rule": rule, "arch": arch, "budget": b,
                                        "decision_mismatch": dm, "threshold_abs_diff": td,
                                        "novelty_abs_diff": nd,
                                        "pu_recall_native": float((hp1 == UNK).mean()),
                                        "known_reject_native": float((vp1 == UNK).mean())})
    return res


def run(ds):
    n51 = _load("n51", "51_nested_inner.py")
    meta, ni, Xf, yf, Xv, yv, Xh = load(ds)
    fams = [c for c in meta["known_classes"] if c != ni]
    X_eval = np.concatenate([Xv, Xh]).astype(np.uint32)
    nv = len(Xv)
    print(f"{ds}: fit {Xf.shape} eval {X_eval.shape} (val {nv}, unknown {len(Xh)})", flush=True)
    jobs = []
    rng = np.random.default_rng(SEED)
    bank_data = [("normal", *banks.balanced_binary(Xf, yf, [ni], rng, BANK_MAX_POS))]
    for c in fams:
        bank_data.append((f"fam{c}", *banks.balanced_binary(Xf, yf, [c], rng, BANK_MAX_POS)))
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(yf == c), min(MC_PER_CLASS, int((yf == c).sum())),
                                     replace=False) for c in meta["known_classes"]])
    classes = sorted(meta["known_classes"])
    enc = {c: i for i, c in enumerate(classes)}
    ymc = np.array([enc[c] for c in yf[idx]])
    assert (np.asarray(classes)[ymc] == yf[idx]).all()           # class-label mapping round trip
    for weighted in (False, True):
        tag = "weighted" if weighted else "unweighted"
        for name, Xb, yb in bank_data:
            jobs.append(((tag, name), Xb, yb, weighted, X_eval))
        jobs.append(((tag, "mc"), Xf[idx], ymc, weighted, X_eval))
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(7, maxtasksperchild=1) as pool:
        res = dict(pool.map(worker, jobs, chunksize=1))
    print(f"  trained + native eval in {time.perf_counter()-t0:.0f}s", flush=True)

    report = {"dataset": ds, "data_dir": str(DATA[ds]), "held_out": meta["held_out_class"],
              "cfg": {**CFG, "epochs": EPOCHS}, "n_eval_val": int(nv), "n_eval_unknown": int(len(Xh)),
              "models": [], "decisions": {}}
    for tag in ("unweighted", "weighted"):
        order = ["normal"] + [f"fam{c}" for c in fams]
        for name in order + ["mc"]:
            r = res[(tag, name)]
            m = r["model"]
            T = m["T"]
            cv = tm_fast.class_votes(m, X_eval).astype(np.int64)
            nvv = r["native_votes"].astype(np.int64)
            cs = tm_fast.class_sums(m, X_eval)
            row = {"weights": tag, "model": name, "kind": "multiclass" if name == "mc" else
                   ("binary_normal" if name == "normal" else "binary_attack"),
                   "n_train": r["n_train"], "train_s": round(r["train_s"], 1),
                   "classes": r["classes"],
                   **compare_votes(nvv, cv, T),
                   "reference_vote_mismatch": int((r["ref_votes"] != nvv).sum()),
                   "class_sums_vs_clipped_native": int((cs != np.clip(nvv, -T, T)).sum()),
                   "label_mismatch_custom": int((cs.argmax(1) != r["native_pred"]).sum()),
                   "label_mismatch_reference": int((np.clip(r["ref_votes"], -T, T).argmax(1)
                                                    != r["native_pred"]).sum()),
                   "saturated_rows": float((np.abs(nvv) > T).any(1).mean()),
                   "tie_rows_clipped": float((np.sort(np.clip(nvv, -T, T), 1)[:, -1]
                                              == np.sort(np.clip(nvv, -T, T), 1)[:, -2]).mean()),
                   "int8_overflow_weights": int(sum((np.abs(w) > 127).sum() for w in m["weights"])),
                   "max_abs_weight": int(max(np.abs(w).max() for w in m["weights"]))}
            # margins
            if name == "mc":
                tn = np.sort(np.clip(nvv, -T, T), 1); tc = np.sort(cs, 1)
                row["margin_mismatch"] = int(((tn[:, -1] - tn[:, -2]) != (tc[:, -1] - tc[:, -2])).sum())
            else:
                cn = np.clip(nvv, -T, T)
                row["margin_mismatch"] = int(((cn[:, 1] - cn[:, 0]) != tm_fast.binary_margin(m, X_eval)).sum())
            # normalised score: vote / attainable |vote|, custom vs reference normaliser
            aw_ref = np.array([float(np.abs(w[ne]).sum()) for ne, w in
                               zip(r["ref_nonempty"], m["weights"])])
            row["normaliser_abs_diff"] = float(np.abs(aw_ref - tm_fast.active_weight(m)).max())
            row["normalised_abs_diff"] = float(np.abs(nvv / np.maximum(aw_ref, 1) -
                                                      cv / np.maximum(tm_fast.active_weight(m), 1)).max())
            # compact serialisation (Phase 6 size accounting) preserves weights?
            comp = n51.tm_compact([m])[0][1]
            row["compact_weight_mismatch"] = int(sum((wc.astype(np.int64) != w[inc.any(1)]).sum()
                                                    for (pk, wc), inc, w in zip(comp, m["include"], m["weights"])))
            report["models"].append(row)
            print(f"  {tag:10s} {name:7s} votes≠{row['unclipped_mismatch']} clip≠{row['clipped_mismatch']} "
                  f"ref≠{row['reference_vote_mismatch']} label≠{row['label_mismatch_custom']} "
                  f"clauses≠{sum(c['custom_vs_native'] for c in r['classes'])} "
                  f"inc/plain≠{sum(c['native_incremental_vs_plain'] for c in r['classes'])} "
                  f"|w|max {row['max_abs_weight']} int8≠{row['compact_weight_mismatch']}", flush=True)
        # decisions: bank set (two-stage + single-stage banks) and multi-class
        nv_b = np.stack([res[(tag, n)]["native_votes"] for n in order], 1).astype(np.int64)
        cv_b = np.stack([tm_fast.class_votes(res[(tag, n)]["model"], X_eval) for n in order], 1).astype(np.int64)
        T = res[(tag, "normal")]["model"]["T"]
        db = decisions(n51, "banks", nv_b[:nv], cv_b[:nv], nv_b[nv:], cv_b[nv:], T, yv, ni, fams, None)
        m = res[(tag, "mc")]["model"]
        nv_m = res[(tag, "mc")]["native_votes"].astype(np.int64)
        cv_m = tm_fast.class_votes(m, X_eval).astype(np.int64)
        dm = decisions(n51, "mc", nv_m[:nv], cv_m[:nv], nv_m[nv:], cv_m[nv:], m["T"], yv, ni, fams, classes)
        report["decisions"][tag] = {"banks": db, "mc": dm}
        print(f"  {tag} decisions: banks {db['decision_mismatch']}/{db['n_decisions']} "
              f"thr {db['threshold_max_abs_diff']:.2e} | mc {dm['decision_mismatch']}/{dm['n_decisions']} "
              f"thr {dm['threshold_max_abs_diff']:.2e}", flush=True)
    report["literal_order_mismatch_bits"] = R.literal_order_check(int(Xf.shape[1]))
    OUT.mkdir(parents=True, exist_ok=True)
    return report


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    out = {}
    for ds in (["unsw", "cic"] if which == "both" else [which]):
        out[ds] = run(ds)
    p = OUT / f"task1_inference{'' if which == 'both' else '_' + which}.json"
    json.dump(out, open(p, "w"), indent=1, default=float)
    print("wrote", p)
