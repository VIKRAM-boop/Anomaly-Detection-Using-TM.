"""
TM implementation audit, Tasks 8 and 9, on real data.

Task 8 (seeding). Representative models (the Normal-vs-attack bank and the
multi-class TM; 300 clauses, T = 75, s = 5, 2 epochs) on 55's outer-fold
data (UNSW-NB15 fold DoS, CICIDS2017 fold PortScan), each trained:
  A, B  seed 42, two separate fresh processes            -> identical?
  C     seed 7, fresh process                            -> different?
  D     seed 42, second model in the SAME process as A'  -> identical to A?
  E     seed 42, in a reused pool worker after another
        model (maxtasksperchild=None)                    -> identical to A?
and the data sampling (banks.balanced_binary, the multi-class sample) is
redrawn with the same seed and compared index by index.

Task 9 (serialisation). For each dataset, and for each architecture
(two-stage banks, single-stage banks, single-stage multi-class) x score
mechanism (clipped, unclipped, zcal) x rule (global, classcond, margin):
  parent  Phase 6's own code: votes (tm_fast) -> 51.mech_scores ->
          18 Calibrated / 24 SingleStage calibrate at 5% on validation ->
          predict on the first N encoded test rows
  saved   ONE pickle with everything inference needs: encoder state
          (phase6_encoders), compact model (51.tm_compact: bit-packed
          non-empty clauses + weights), T, class labels and bank order,
          mechanism, zcal mean / sd, gate threshold, rule threshold(s), the
          tie-break jitter seed
  child   a FRESH process importing only numpy, pandas, tm_fast and
          phase6_encoders: raw test records -> encoder -> votes -> scores ->
          decisions, with the rule written out independently of 18 / 24
compared: encodings (== stored X_test rows), votes, scores, thresholds,
novelty, predicted labels. No metric is computed from test rows.

Writes ~/tm_scratch/audit/task8_9.json
Usage: 73_seed_serial.py <unsw|cic>   |   73_seed_serial.py --child <pkl> <out.npz>
"""
import importlib.util
import json
import multiprocessing as mp
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path.home() / "tm_scratch" / "audit"
N_ROWS = 3000
FOLD = {"unsw": "DoS", "cic": "PortScan"}
CFG = {"clauses": 300, "T": 75, "s": 5.0}


# ============================ child ============================

def child(pkl, out):
    import tm_fast
    import phase6_encoders as penc
    o = pickle.load(open(pkl, "rb"))
    st, ds = o["encoder"], o["ds"]
    if ds == "unsw":
        X = penc.unsw_transform(st, o["raw"])
    else:
        X = penc.cic_transform(st, *o["raw"])
    def unpack(comp):
        T, cls = comp
        inc = [np.unpackbits(p, axis=1)[:, :2 * o["n_features"]].astype(bool) for p, _ in cls]
        return {"T": T, "n_features": o["n_features"], "include": inc,
                "weights": [w.astype(np.int64) for _, w in cls]}
    models = [unpack(c) for c in o["models"]]
    T = models[0]["T"]
    if o["arch"] == "single_mc":
        V = tm_fast.class_votes(models[0], X).astype(np.float64)
        S = np.clip(V, -T, T) if o["mech"] == "clipped" else V
    else:
        V = np.stack([tm_fast.class_votes(m, X) for m in models], 1).astype(np.float64)
        S = (np.clip(V, -T, T)[..., 1] - np.clip(V, -T, T)[..., 0]) if o["mech"] == "clipped" \
            else (V[..., 1] - V[..., 0])
    S = S + np.random.default_rng(o["jitter_seed"]).uniform(0, 1e-3, S.shape)     # Phase 6's tie-break
    if o["mech"] == "zcal":
        S = (S - o["mu"]) / o["sd"]
    thr, rule = o["thr"], o["rule"]
    if o["arch"] == "two_stage":
        b, f = S[:, 0], S[:, 1:]
        labels = np.asarray(o["families"])
    else:
        b, f = None, S
        labels = np.asarray(o["classes"])
    srt = np.sort(f, 1)
    j = f.argmax(1)
    if rule == "global":
        nov = -srt[:, -1]
        cut = thr["theta"]
    elif rule == "margin":
        nov = -(srt[:, -1] - srt[:, -2])
        cut = thr["theta"]
    else:
        tau = np.asarray(thr["tau"])
        nov = tau[j] - f[np.arange(len(f)), j]
        cut = 0.0
    pred = labels[j].astype(np.int64)
    if b is None:
        pred[nov > cut] = 99
    else:
        gated = b < thr["tau_b"]
        pred = np.where(gated, pred, o["ni"])
        pred[gated & (nov > cut)] = 99
    np.savez(out, X=X, V=V, S=S, nov=nov, pred=pred)


# ============================ Task 8 ============================

def _train(job):
    from tmu.tsetlin_machine import TMClassifier
    import tm_fast
    kind, X, y, seed, n_models = job
    outs = []
    for _ in range(n_models):            # n_models > 1: further models in the SAME process
        np.random.seed(seed)
        tm = TMClassifier(CFG["clauses"], CFG["T"], CFG["s"])
        for _ in range(2):
            tm.fit(X, y)
        m = tm_fast.extract_tm(tm)
        outs.append((np.concatenate([i.ravel() for i in m["include"]]),
                     np.concatenate(m["weights"]), tm.predict(X[:3000])))
    return outs


def same(a, b):
    return bool((a[0] == b[0]).all() and (a[1] == b[1]).all() and (a[2] == b[2]).all())


def task8(o55, u):
    import banks
    Dn = o55.tm_data(u, "none")
    X, y, ni = Dn["X_fit"], Dn["y_fit"], Dn["ni"]
    r1, r2 = np.random.default_rng(42), np.random.default_rng(42)
    s1 = [banks.balanced_binary(X, y, [c], r1, 10000) for c in [ni] + sorted(set(np.unique(y)) - {ni})]
    s2 = [banks.balanced_binary(X, y, [c], r2, 10000) for c in [ni] + sorted(set(np.unique(y)) - {ni})]
    sampling_same = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(s1, s2))
    r3 = np.random.default_rng(7)
    s3 = banks.balanced_binary(X, y, [ni], r3, 10000)
    sampling_diff = not np.array_equal(s1[0][0], s3[0])
    Xb, yb = (np.ascontiguousarray(s1[0][0], dtype=np.uint32), s1[0][1].astype(np.uint32))
    rng = np.random.default_rng(42)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), min(5000, int((y == c).sum())), replace=False)
                          for c in np.unique(y)])
    classes = sorted(np.unique(y).tolist())
    Xm = np.ascontiguousarray(X[idx], dtype=np.uint32)
    ym = np.array([classes.index(c) for c in y[idx]], dtype=np.uint32)
    res = {"sampling_same_seed_identical": sampling_same, "sampling_other_seed_differs": sampling_diff}
    ctx = mp.get_context("spawn")
    for kind, Xk, yk in (("normal_bank", Xb, yb), ("multiclass", Xm, ym)):
        with ctx.Pool(3, maxtasksperchild=1) as pool:
            A, B, C = pool.map(_train, [(kind, Xk, yk, 42, 1), (kind, Xk, yk, 42, 1), (kind, Xk, yk, 7, 1)],
                               chunksize=1)
        with ctx.Pool(1, maxtasksperchild=1) as pool:
            Dm = pool.map(_train, [(kind, Xk, yk, 42, 2)])[0]          # two models, one process
        with ctx.Pool(1) as pool:                                       # reused worker
            E = pool.map(_train, [(kind, Xk, yk, 7, 1), (kind, Xk, yk, 42, 1)], chunksize=1)[1]
        res[kind] = {
            "fresh_same_seed_identical": same(A[0], B[0]),
            "fresh_other_seed_differs": not same(A[0], C[0]),
            "other_seed_label_agreement": float((A[0][2] == C[0][2]).mean()),
            "same_process_first_model_identical_to_fresh": same(A[0], Dm[0]),
            "same_process_second_model_identical_to_fresh": same(A[0], Dm[1]),
            "reused_worker_identical_to_fresh": same(A[0], E[0]),
            "reused_worker_label_agreement": float((A[0][2] == E[0][2]).mean()),
        }
        print(u, kind, res[kind], flush=True)
    return res


# ============================ Task 9 ============================

def task9(o55, u, ds):
    from tmu.tsetlin_machine import TMClassifier
    import tm_fast
    n51, ev, ss = o55.n51, o55.n51.ev, o55.n51.ss
    st, info, raw = o55.outer_encoder(u, keep_test_rows=N_ROWS)
    Dn = o55.tm_data(u, "none")
    X, y, ni = Dn["X_fit"], Dn["y_fit"], Dn["ni"]
    fams = sorted(set(np.unique(y).tolist()) - {ni})
    classes = sorted(np.unique(y).tolist())
    Xv, yv, Xt = Dn["X_val"], Dn["y_val"], Dn["X_test"][:N_ROWS]
    # validation subsample as Phase 6 (every attack row, <= 50,000 Normal)
    keep = n51.val_subsample(yv, ni)
    Xv, yv = Xv[keep], yv[keep]
    import banks
    rng = np.random.default_rng(42)
    bank_models = {}
    for name, c in [("normal", ni)] + [(f"fam{c}", c) for c in fams]:
        Xb, yb = banks.balanced_binary(X, y, [c], rng, 5000)
        np.random.seed(42)
        tm = TMClassifier(CFG["clauses"], CFG["T"], CFG["s"])
        tm.fit(np.ascontiguousarray(Xb, dtype=np.uint32), yb.astype(np.uint32))
        bank_models[name] = tm_fast.extract_tm(tm)
    rng = np.random.default_rng(42)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), min(3000, int((y == c).sum())), replace=False)
                          for c in classes])
    np.random.seed(42)
    tm = TMClassifier(CFG["clauses"], CFG["T"], CFG["s"])
    tm.fit(np.ascontiguousarray(X[idx], dtype=np.uint32), np.array([classes.index(c) for c in y[idx]], np.uint32))
    mc = tm_fast.extract_tm(tm)
    order = ["normal"] + [f"fam{c}" for c in fams]
    rows = []
    tmp = Path(tempfile.mkdtemp(dir=OUT))
    for arch in ("two_stage", "single_banks", "single_mc"):
        if arch == "single_mc":
            ms = [mc]
            vv, vt = tm_fast.class_votes(mc, Xv), tm_fast.class_votes(mc, Xt)
            own = [yv == c for c in classes]
        else:
            ms = [bank_models[n] for n in order]
            vv = np.stack([tm_fast.class_votes(m, Xv) for m in ms], 1)
            vt = np.stack([tm_fast.class_votes(m, Xt) for m in ms], 1)
            own = [yv == ni] + [yv == c for c in fams]
        T = ms[0]["T"]
        allm = n51.mech_scores(vv, [vt], T, yv, own)
        for mech in ("clipped", "unclipped", "zcal"):
            vs, (ts,) = allm[mech]
            for rule in ("global", "classcond", "margin"):
                if arch == "two_stage":
                    r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": yv, "families": fams,
                         "meta": {"normal_idx": ni, "unknown_label": 99}}
                    cal = ev.Calibrated(r)
                    thr = cal.calibrate(rule, 0.05)
                    pred, nov = cal.predict(rule, ts[:, 0], ts[:, 1:], thr)
                    nov = np.where(ts[:, 0] < cal.tau_b, nov, nov + ev.BIG)   # undo the -BIG display offset
                    sthr = {"tau_b": cal.tau_b, "theta": thr.get("theta"),
                            "tau": [thr["tau_k"][c] for c in fams] if rule == "classcond" else None}
                else:
                    cl = [ni] + fams if arch == "single_banks" else classes
                    sg = ss.SingleStage(cl, vs, yv, 99)
                    thr = sg.calibrate(rule, 0.05)
                    pred, nov = sg.predict(rule, ts, thr)
                    sthr = {"theta": thr["theta"], "tau": list(thr["tau"]) if rule == "classcond" else None}
                # zcal parameters as 51.mech_scores computes them (on unclipped, jittered validation scores)
                vun = allm["unclipped"][0]
                mu = np.array([vun[own[k], k].mean() if own[k].sum() >= 20 else vun[:, k].mean() for k in range(vun.shape[1])])
                sd = np.maximum(np.array([vun[own[k], k].std() if own[k].sum() >= 20 else vun[:, k].std()
                                          for k in range(vun.shape[1])]), 1e-6)
                obj = {"ds": ds, "encoder": st, "raw": raw, "models": n51.tm_compact(ms),
                       "n_features": ms[0]["n_features"], "arch": arch, "mech": mech, "rule": rule, "thr": sthr,
                       "mu": mu, "sd": sd, "jitter_seed": 2, "ni": ni, "families": fams,
                       "classes": ([ni] + fams) if arch == "single_banks" else classes}
                p = tmp / "pipe.pkl"
                pickle.dump(obj, open(p, "wb"))
                o = tmp / "out.npz"
                r_ = subprocess.run([sys.executable, __file__, "--child", str(p), str(o)], capture_output=True, text=True)
                if r_.returncode != 0:
                    raise SystemExit(r_.stderr[-3000:])
                c = np.load(o)
                Vt = vt.astype(np.float64)
                row = {"arch": arch, "mech": mech, "rule": rule,
                       "encoding_mismatch": int((c["X"] != Xt).sum()),
                       "vote_mismatch": int((c["V"] != Vt).sum()),
                       "score_max_abs_diff": float(np.abs(c["S"] - ts).max()),
                       "novelty_max_abs_diff": float(np.abs(c["nov"] - nov).max()),
                       "decision_mismatch": int((c["pred"] != pred).sum()),
                       "pickle_bytes": p.stat().st_size, "n_rows": int(len(Xt)),
                       "unknown_rate": float((pred == 99).mean())}
                rows.append(row)
                print(u, arch, mech, rule, {k: row[k] for k in ("encoding_mismatch", "vote_mismatch",
                      "score_max_abs_diff", "novelty_max_abs_diff", "decision_mismatch")}, flush=True)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return {"fold": u, "encoder_verified": info, "rows": rows}


def main():
    ds = sys.argv[1]
    saved, sys.argv = sys.argv, ["55", ds]
    spec = importlib.util.spec_from_file_location("o55", HERE / "55_outer_refit.py")
    o55 = importlib.util.module_from_spec(spec)
    sys.modules["o55"] = o55
    spec.loader.exec_module(o55)
    sys.argv = saved
    u = FOLD[ds]
    res = {"task8": task8(o55, u), "task9": task9(o55, u, ds)}
    p = OUT / "task8_9.json"
    allr = json.load(open(p)) if p.exists() else {}
    allr[ds] = res
    json.dump(allr, open(p, "w"), indent=1, default=float)
    print("wrote", p)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
