"""
Phase 6, Tasks 1 and 3: refit the nested-selected configurations on the
outer folds and evaluate them ONCE on the outer test.

For every system (TM, OpenSATM, RF, XGBoost), size budget and outer family
u, 54_nested_select.py chose one configuration from inner results only.
That configuration is trained on u's outer fit data with seeds 7, 42, 99,
1234 and 2024 (v1: 7, 42, 1234) (the recipe it was selected under: banks <= 10,000 positives, multi-
class TM <= 10,000 rows per class, trees on the capped real rows), its
thresholds are calibrated on u's known validation rows at 1/5/10%, and it
is scored on u's test rows with Phase 5's metric code (30's evaluate /
summarise). Identical (u, configuration, seed) models are trained once and
shared across systems and budgets.

Strict size budgets (revision, 2026-12). Before a refitted configuration is
evaluated, its actual outer pipeline is sized for every seed: encoder
(refitted on u's outer fit rows and verified against the stored encoding),
compact model, and rejection/calibration state (54.rejection_bytes). If the
largest seed's pipeline exceeds the budget, the configuration is discarded
WITHOUT being evaluated and the next one in 54's fixed fallback order is
tried; if none fits, the budget is reported infeasible for u. Sizes are the
only information used: no outer test result is consulted to choose.
Calibrated thresholds and rejection counts are stored per seed.

UNSW-NB15 outer data: Phase 5's openset_medium_<u>[_none] (corrected
windows); continuous tree inputs rebuilt as 20 builds them. CICIDS2017: the
Phase 6 rebuild (40_cicids_prepare.py with CIC_WINDOWS=phase6).

Writes ~/tm_scratch/phase6/<ds>/outer.json (+ per-fold caches).

Usage: 55_outer_refit.py <unsw|cic> [family ...]
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

DS = sys.argv[1]
if DS == "cic":
    os.environ["TM_FAMILIES"] = "Bot,BruteForce,DDoS,DoS,PortScan,WebAttack"
DATA = Path.home() / "tm_scratch" / ("data_v2" if DS == "unsw" else "data_cic6")
os.environ["TM_DATA_DIR"] = str(DATA)
n51 = _load("n51", "51_nested_inner.py")
t2 = _load("t2", "30_task2_compare.py")
import banks  # noqa: E402
import tm_fast  # noqa: E402

SEEDS = [7, 42, 99, 1234, 2024]
SEEDS_V1 = [7, 42, 1234]
UNK = 99
# P6_ROOT (audit, 78_budget_refit.py): optional alternative working folder; default = Phase 6's
ROOT = Path(os.environ["P6_ROOT"]) if os.environ.get("P6_ROOT") else n51.OUT / DS

P6_TM_DEFAULTS = {"s": 5.0, "epochs": 1, "weighted": False}

def mkey(s):
    """Model identity (what has to be trained), independent of the rule.
    Revision 2: s, epochs and weighting are part of the identity whenever
    they differ from Phase 6's fixed values (so Phase 6 keys are unchanged and
    a configuration's training parameters can never be dropped)."""
    if "arch" in s:
        kind = "mc" if s["family"] == "mc" else "bank"
        cfg = s["cfg"]
        unknown = set(cfg) - banks.TM_CONFIG_KEYS
        if unknown:
            raise ValueError(f"TM configuration keys that would be ignored: {sorted(unknown)}")
        extra = tuple(cfg.get(k, v) for k, v in P6_TM_DEFAULTS.items())
        base = (kind, s["resampling"], cfg["clauses"], cfg["T"])
        return base if extra == tuple(P6_TM_DEFAULTS.values()) else base + extra
    c = s["cfg"]
    return (s["model"], s["repr"], c["n_estimators"], c.get("max_leaf_nodes") or 0, c.get("max_depth") or 0)

# ---------------- data ----------------

def tm_data(u, st):
    sfx = "" if st == "smote" else "_none"
    d = DATA / f"openset_medium_{u.lower()}{sfx}"
    L = lambda n: np.load(d / f"{n}.npy")
    meta = json.load(open(d / "meta.json"))
    return dict(X_fit=L("X_fit"), y_fit=L("y_fit").astype(np.int64), X_val=L("X_val"),
                y_val=L("y_val").astype(np.int64), X_test=L("X_test"), y_test=L("y_test").astype(np.int64),
                ni=meta["all_class_names"].index("Normal"))

def tree_data(u, rep):
    d = DATA / f"openset_medium_{u.lower()}_none"
    yv = np.load(d / "y_val.npy").astype(np.int64)
    yt = np.load(d / "y_test.npy").astype(np.int64)
    if rep == "boolean":
        return (np.load(d / "X_fit.npy").astype(np.float32), np.load(d / "y_fit.npy").astype(np.int64),
                np.load(d / "X_val.npy").astype(np.float32), yv, np.load(d / "X_test.npy").astype(np.float32), yt)
    if DS == "cic":
        return (np.load(d / "C_fit.npy"), np.load(d / "y_fit.npy").astype(np.int64), np.load(d / "C_val.npy"), yv,
                np.load(d / "C_test.npy"), yt)
    cache = ROOT / "cont_cache" / u.lower()
    if not (cache / "C_test.npy").exists():
        os.environ["BASELINE_REPR"] = "continuous_medium"
        bl = _load("bl", "20_openset_baselines.py")
        import pandas as pd
        tr_all = pd.read_parquet(DATA / "temporal" / "train_windowed.parquet")
        excl = DATA / f"temporal_excl_{u.lower()}"
        tr_f = pd.read_parquet(excl / "train_windowed.parquet")
        te_f = pd.read_parquet(excl / "test_windowed.parquet")
        for f in (tr_all, tr_f, te_f):
            f["attack_cat"] = f["attack_cat"].replace({"Backdoors": "Backdoor"})
        Xf, yf, Xv, yv2, Xt, yt2, *_ = bl.load_partitions(u, tr_f, te_f, tr_all)
        Xc, yc = bl.cap(Xf, yf, np.random.default_rng(42))
        assert np.array_equal(yc, np.load(d / "y_fit.npy")) and np.array_equal(yv2, yv)
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "C_fit.npy", Xc); np.save(cache / "C_val.npy", Xv); np.save(cache / "C_test.npy", Xt)
    return (np.load(cache / "C_fit.npy"), np.load(d / "y_fit.npy").astype(np.int64), np.load(cache / "C_val.npy"),
            yv, np.load(cache / "C_test.npy"), yt)

# ---------------- training ----------------

def train_tm(u, keys):
    """keys: TM model keys for fold u -> {(key, seed): (models_or_model, classes)}."""
    jobs, meta = [], {}
    D = {}
    for key in keys:
        kind, st, C, T, *extra = key
        if st not in D:
            D[st] = tm_data(u, st)
        X, y, ni = D[st]["X_fit"], D[st]["y_fit"], D[st]["ni"]
        fams = sorted(set(np.unique(y).tolist()) - {ni})
        # the configuration selected in the inner loop (revision 2: s, epochs
        # and weighting from the key, not re-typed constants)
        cfg = {"clauses": C, "T": T, **dict(zip(P6_TM_DEFAULTS, extra or P6_TM_DEFAULTS.values()))}
        for seed in SEEDS:
            if kind == "bank":
                rng = np.random.default_rng(seed)
                Xb, yb = banks.balanced_binary(X, y, [ni], rng, n51.BANK_MAX_POS)
                jobs.append((((key, seed), "normal"), Xb, yb, cfg, seed))
                for c in fams:
                    Xb, yb = banks.balanced_binary(X, y, [c], rng, n51.BANK_MAX_POS)
                    jobs.append((((key, seed), f"fam{c}"), Xb, yb, cfg, seed))
                meta[(key, seed)] = ["normal"] + [f"fam{c}" for c in fams]
            else:
                rng = np.random.default_rng(seed)
                idx = np.concatenate([rng.choice(np.where(y == c)[0], min(n51.MC_PER_CLASS, int((y == c).sum())),
                                                 replace=False) for c in np.unique(y)])
                classes = sorted(np.unique(y).tolist())
                enc = {c: i for i, c in enumerate(classes)}
                jobs.append(("MCS", (key, seed), cfg, X[idx], np.array([enc[c] for c in y[idx]]), seed))
                meta[(key, seed)] = classes
    jobs.sort(key=lambda j: (j[2]["clauses"] * 36) if j[0] == "MCS" else j[3]["clauses"], reverse=True)
    with mp.get_context("spawn").Pool(n51.N_WORKERS, maxtasksperchild=1) as pool:
        res = pool.map(_dispatch, jobs, chunksize=1)
    out = {}
    for key, m in res:
        if key[0] == "MCS":
            out[key[1]] = (m, meta[key[1]])
        else:
            (ks, bank) = key
            out.setdefault(ks, ({}, meta[ks]))[0][bank] = m
    return out, D

def _dispatch(job):
    if job[0] == "MCS":
        _, k, cfg, X, y, seed = job
        models, _ = n51.fit_mc(cfg, X, y, seed)          # revision 2: cfg["epochs"] epochs
        return ("MCS", k), models[max(models)]
    key, Xb, yb, cfg, seed = job
    ck = banks._train_one((key, Xb, yb, cfg, seed, None, None))[1]
    return key, ck[max(ck)]

# ---------------- decisions ----------------

def tm_decisions(sel, model, classes_or_order, Dst, check_only=False):
    """Calibrate on outer validation, apply to outer test; one rule.
    check_only (revision 2): calibrate on outer validation only and return
    the budgets whose calibration is infeasible (no test row is touched)."""
    y_val, y_test, ni = Dst["y_val"], Dst["y_test"], Dst["ni"]
    rule, mech, arch = sel["rule"], sel["mech"], sel["arch"]
    if arch == "single_mc":
        m = model
        classes = classes_or_order
        vv, vt = tm_fast.class_votes(m, Dst["X_val"]), tm_fast.class_votes(m, Dst["X_test"])
        own = [y_val == c for c in classes]
        T = m["T"]
    else:
        order = classes_or_order
        ms = [model[n] for n in order]
        vv = np.stack([tm_fast.class_votes(m, Dst["X_val"]) for m in ms], 1)
        vt = np.stack([tm_fast.class_votes(m, Dst["X_test"]) for m in ms], 1)
        fams = [int(n[3:]) for n in order[1:]]
        classes = [ni] + fams
        own = [y_val == ni] + [y_val == c for c in fams]
        T = ms[0]["T"]
    vs, (ts,) = n51.mech_scores(vv, [vt], T, y_val, own)[mech]
    THR = {}
    fams = [c for c in classes if c != ni]
    rr = "margin" if rule == "relmargin" else rule
    dec = {}
    if check_only:
        if arch == "two_stage":
            r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": fams,
                 "meta": {"normal_idx": ni, "unknown_label": UNK}}
            cal = (n51.RelCal if rule == "relmargin" else n51.ev.Calibrated)(r)
        else:
            cal = (n51.RelSingle if rule == "relmargin" else n51.ss.SingleStage)(classes, vs, y_val, UNK)
        return [t2.bkey(b) for b in t2.BUDGETS if not cal.calibrate(rr, b).get("feasible", True)]
    if arch == "two_stage":
        r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": fams,
             "meta": {"normal_idx": ni, "unknown_label": UNK}}
        cal = (n51.RelCal if rule == "relmargin" else n51.ev.Calibrated)(r)
        for b in t2.BUDGETS:
            thr = cal.calibrate(rr, b)
            THR[t2.bkey(b)] = {**jsonable(thr), "gate_tau_b": float(cal.tau_b)}
            vp, _ = cal.predict(rr, vs[:, 0], vs[:, 1:], thr)
            tp, nov = cal.predict(rr, ts[:, 0], ts[:, 1:], thr)
            dec[(rule, t2.bkey(b))] = (vp, None, tp, nov)
    else:
        sgl = (n51.RelSingle if rule == "relmargin" else n51.ss.SingleStage)(classes, vs, y_val, UNK)
        for b in t2.BUDGETS:
            thr = sgl.calibrate(rr, b)
            THR[t2.bkey(b)] = jsonable(thr)
            vp, _ = sgl.predict(rr, vs, thr)
            tp, nov = sgl.predict(rr, ts, thr)
            dec[(rule, t2.bkey(b))] = (vp, None, tp, nov)
    return t2.evaluate(dec, y_val, y_test, ni, fams, classes), THR

def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ---------------- outer encoders (refitted, verified, sized) ----------------

import phase6_encoders as penc  # noqa: E402

def m09_consts():
    m = n51.m09
    return {k: getattr(m, k) for k in ("DROP_COLS", "CATEGORICAL_COLS", "WINDOW_SCALES", "BINARY_PASSTHROUGH_COLS",
                                       "WINDOW_FEATURE_SUFFIXES", "QUANTILE_LEVELS")}

def unsw_outer_frames(u):
    import pandas as pd
    wd = DATA / f"temporal_excl_{u.lower()}"
    tr = pd.read_parquet(wd / "train_windowed.parquet")
    te = pd.read_parquet(wd / "test_windowed.parquet")
    for f in (tr, te):
        f["attack_cat"] = f["attack_cat"].replace(n51.m09.LABEL_FIXES)
    tr = tr.sort_values("ts").reset_index(drop=True)
    tr = tr[tr["attack_cat"] != u].reset_index(drop=True)
    val_time = tr["ts"].iloc[int(len(tr) * (1 - n51.m09.VAL_FRACTION))]
    return tr[tr["ts"] < val_time].reset_index(drop=True), te

def cic_outer_raw(u):
    """40's arrays for fold u (CIC_WINDOWS=phase6): fit rows' numeric matrix
    and protocol, test rows' numeric matrix, protocol and labels."""
    c40, df, V, num_cols = n51.cic_cache()
    V = np.asarray(V)
    names = sorted(c40.FAMILIES + ["Normal"])
    cls = {n: i for i, n in enumerate(names)}
    labelled = df["family"].notna().to_numpy()
    y_all = np.full(len(df), -1, np.int64)
    y_all[labelled] = df.loc[labelled, "family"].map(cls).to_numpy()
    part = c40.split_by_class(df)
    h = cls[u]
    fit = (part == "fit") & (y_all >= 0) & (y_all != h)
    test = (part == "test") & (y_all >= 0)
    W = c40.windows(df, ~((y_all == h) & np.isin(part, ["fit", "val"]))).to_numpy(np.float32)
    W6 = c40.windows(df, (y_all != h) & (part != "test")).to_numpy(np.float32)
    Xfit = np.concatenate([V[fit], W6[fit]], 1)
    Xtest = np.concatenate([V[test], W[test]], 1)
    proto = df["Protocol"].astype(str).to_numpy()
    cats = pd_categories(proto)
    return Xfit, proto[fit], Xtest, proto[test], y_all[test], cats, list(c40.QUANTILE_LEVELS)

def pd_categories(x):
    import pandas as pd
    return list(pd.Categorical(x).categories)

def outer_encoder(u, keep_test_rows=0):
    """-> (state, info{bytes, verified}, test_raw or None)."""
    d = DATA / f"openset_medium_{u.lower()}_none"
    X_test = np.load(d / "X_test.npy")
    if DS == "unsw":
        fit_df, te = unsw_outer_frames(u)
        st = penc.unsw_fit(fit_df, m09_consts())
        Xb = penc.unsw_transform(st, te)
        ok_b = Xb.shape == X_test.shape and np.array_equal(Xb, X_test)
        cc = ROOT / "cont_cache" / u.lower() / "C_test.npy"
        Ct = penc.unsw_cont_transform(st, te)
        ok_c = bool(cc.exists() and np.load(cc).shape == Ct.shape and np.allclose(np.load(cc), Ct, equal_nan=True))
        raw = te.iloc[:keep_test_rows].reset_index(drop=True) if keep_test_rows else None
    else:
        Xfit, pfit, Xtest, ptest, _, cats, levels = cic_outer_raw(u)
        st = penc.cic_fit(Xfit, pfit, levels, cats)
        Xb = penc.cic_transform(st, Xtest, ptest)
        ok_b = Xb.shape == X_test.shape and np.array_equal(Xb, X_test)
        Ct = penc.cic_cont_transform(st, Xtest, ptest)
        C_stored = np.load(d / "C_test.npy")
        ok_c = bool(C_stored.shape == Ct.shape and np.allclose(C_stored, Ct))
        raw = (Xtest[:keep_test_rows], ptest[:keep_test_rows]) if keep_test_rows else None
    info = {"enc_bool": n51.packed_bytes(penc.state_for_size(st, "boolean")),
            "enc_cont": n51.packed_bytes(penc.state_for_size(st, "continuous")),
            "verified_boolean": bool(ok_b), "verified_continuous": bool(ok_c)}
    return st, info, raw

def encoder_info(u):
    path = ROOT / "outer_encoders.json"
    allinfo = json.load(open(path)) if path.exists() else {}
    if u not in allinfo:
        _, info, _ = outer_encoder(u)
        allinfo[u] = info
        json.dump(allinfo, open(path, "w"), indent=1)
    if not allinfo[u]["verified_boolean"]:
        raise SystemExit(f"{u}: refitted boolean encoder does not reproduce the stored X_test")
    return allinfo[u]

# ---------------- trees ----------------

def tree_fit(u, s, seed, cache_data):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    rep = s["repr"]
    if rep not in cache_data:
        cache_data[rep] = tree_data(u, rep)
    Xf, yf, Xv, yv, Xt, yt = cache_data[rep]
    classes = sorted(np.unique(yf).tolist())
    t0 = time.perf_counter()
    if s["model"] == "rf":
        m = RandomForestClassifier(random_state=seed, n_jobs=n51.TREE_JOBS, **s["cfg"]).fit(Xf, yf)
        size = n51.packed_bytes(n51.rf_compact(m))
    else:
        enc = {c: i for i, c in enumerate(classes)}
        ye = np.array([enc[c] for c in yf])
        w = len(ye) / (len(classes) * np.bincount(ye))
        m = XGBClassifier(random_state=seed, n_jobs=n51.TREE_JOBS, tree_method="hist", eval_metric="mlogloss",
                          **s["cfg"]).fit(Xf, ye, sample_weight=w[ye])
        size = n51.packed_bytes(n51.xgb_compact(m))
    return (m, classes), size, time.perf_counter() - t0

def tree_eval(u, s, seed, mc, cache_data):
    m, classes = mc
    Xf, yf, Xv, yv, Xt, yt = cache_data[s["repr"]]
    names = json.load(open(DATA / f"openset_medium_{u.lower()}" / "meta.json"))["all_class_names"]
    ni = names.index("Normal")
    fams = [c for c in classes if c != ni]
    pv, pt = m.predict_proba(Xv), m.predict_proba(Xt)
    cl = np.asarray(classes)
    def z(P):
        o = np.argsort(-P, 1)[:, :2]
        return np.take_along_axis(P, o, 1), cl[o[:, 0]]
    vt_, va_ = z(pv)
    tt_, ta_ = z(pt)
    zz = {"val_top": vt_, "val_arg": va_, "test_top": tt_, "test_arg": ta_}
    dec_all = t2.tree_rules(zz, seed)
    dec = {k: v for k, v in dec_all.items() if k[0] == s["rule"]}
    # the thresholds tree_rules used (same RNG sequence)
    rng = np.random.default_rng(seed)
    thr = {}
    for rule in t2.TREE_RULES:
        nv = (-vt_[:, 0] if rule == "global" else -(vt_[:, 0] - vt_[:, 1])).astype(np.float64)
        if n51.core.LEGACY:
            nv = nv + rng.uniform(0, 1e-7, len(nv))
            rng.uniform(0, 1e-7, len(tt_))
        if rule == s["rule"]:
            for b in t2.BUDGETS:
                if n51.core.LEGACY:
                    t_ = float(np.sort(nv)[::-1][int(round(b * len(nv)))])
                else:
                    t_ = n51.core.topk_threshold(nv, n51.core.max_rejections(b, len(nv)))["theta"]
                thr[t2.bkey(b)] = {"novelty_threshold": t_,
                                   "score": "-(top probability)" if rule == "global" else "-(top-two margin)"}
    return t2.evaluate(dec, yv, yt, ni, fams, classes), thr

# ---------------- strict budgets with fallback ----------------

def ckey(u, s, seed):
    return f"{u}|{json.dumps(list(mkey(s)))}|{seed}|{s.get('arch', s.get('model'))}|{s.get('mech', '')}|{s['rule']}"

def main():
    s54 = _load("s54", "54_nested_select.py")
    sel = json.load(open(ROOT / "selection.json"))["selection"]
    fams = sys.argv[2:] or n51_fams()
    n_cls = len(n51_fams())
    cache_path, out_path = ROOT / "outer_cache_v2.json", ROOT / "outer_budget_enforcement.json"
    cache = json.load(open(cache_path)) if cache_path.exists() else {}
    outcomes = json.load(open(out_path)) if out_path.exists() else {}
    for u in fams:
        if u in outcomes:
            print(f"{u}: done earlier", flush=True)
            continue
        t0 = time.perf_counter()
        enc = encoder_info(u)
        def pipe(c, model_bytes):
            if "arch" in c:
                return enc["enc_bool"] + model_bytes + s54.rejection_bytes("tm", c["arch"], c["mech"], c["rule"], n_cls)
            e = enc["enc_bool"] if c["repr"] == "boolean" else enc["enc_cont"]
            return e + model_bytes + s54.rejection_bytes("tree", None, None, c["rule"], n_cls)
        state = {}
        for system, by_b in sel.items():
            for bname, by_u in by_b.items():
                s = by_u.get(u)
                if s is None or s.get("infeasible"):
                    state[(system, bname)] = {"status": "infeasible_inner"}
                else:
                    state[(system, bname)] = {"ranked": [s] + s.get("fallback", []), "i": 0, "attempts": []}
        sizes, models, D, fit_s = {}, {}, {}, {}
        mk = lambda c: json.dumps(list(mkey(c)))
        def train_needed(cands):
            tm_keys = sorted({mkey(c) for c in cands if "arch" in c
                              and any((mk(c), sd) not in models for sd in SEEDS)})
            if tm_keys:
                trained, Dd = train_tm(u, tm_keys)
                D.update(Dd)
                for (key, seed), (m, order) in trained.items():
                    ms = [m] if key[0] == "mc" else [m[n] for n in order]
                    k = (json.dumps(list(key)), seed)
                    models[k] = (m, order)
                    sizes[k] = n51.packed_bytes(n51.tm_compact(ms))
            D.setdefault("_trees", {})
            for c in cands:
                if "arch" in c:
                    continue
                for seed in SEEDS:
                    k = (mk(c), seed)
                    if k not in models:
                        models[k], sizes[k], fit_s[k] = tree_fit(u, c, seed, D["_trees"])
        feas_cache = {}
        def feasibility(c):
            """{seed: [infeasible budgets]} on outer validation (no test row)."""
            if "arch" not in c or n51.core.LEGACY:
                return {}
            key = (mk(c), c["arch"], c["mech"], c["rule"])
            if key not in feas_cache:
                stt = c["resampling"]
                if stt not in D:
                    D[stt] = tm_data(u, stt)
                feas_cache[key] = {sd: bad for sd in SEEDS
                                   for bad in [tm_decisions(c, *models[(mk(c), sd)], D[stt], check_only=True)] if bad}
            return feas_cache[key]
        while True:
            pending = [(k, st) for k, st in state.items() if "status" not in st]
            if not pending:
                break
            train_needed([st["ranked"][st["i"]] for _, st in pending])
            for (system, bname), st in pending:
                c = st["ranked"][st["i"]]
                cap = s54.BUDGETS[bname]
                pb = [pipe(c, sizes[(mk(c), sd)]) for sd in SEEDS]
                infeas = feasibility(c) if (cap is None or max(pb) <= cap) else None
                if infeas:          # revision 2: calibration infeasible on OUTER VALIDATION -> fallback
                    st["attempts"].append({"rank": st["i"], "cand": c["cand"], "reason": "calibration_infeasible",
                                           "infeasible": infeas})
                    st["i"] += 1
                    if st["i"] >= len(st["ranked"]):
                        st["status"] = "infeasible_refit"
                elif cap is None or max(pb) <= cap:
                    st.update(status="ok", chosen=c, rank=st["i"], pipeline_bytes=pb,
                              model_bytes=[sizes[(mk(c), sd)] for sd in SEEDS])
                else:
                    st["attempts"].append({"rank": st["i"], "cand": c["cand"], "pipeline_max": max(pb),
                                           "inner_size_max": c["size_max"]})
                    st["i"] += 1
                    if st["i"] >= len(st["ranked"]):
                        st["status"] = "infeasible_refit"
        for (system, bname), st in state.items():
            if st.get("status") != "ok":
                continue
            c = st["chosen"]
            for seed in SEEDS:
                ck = ckey(u, c, seed)
                if ck in cache:
                    continue
                k = (mk(c), seed)
                if "arch" in c:
                    stt = c["resampling"]
                    if stt not in D:
                        D[stt] = tm_data(u, stt)
                    m, order = models[k]
                    ev_, thr = tm_decisions(c, m, order, D[stt])
                else:
                    ev_, thr = tree_eval(u, c, seed, models[k], D["_trees"])
                cache[ck] = {"eval": ev_, "thresholds": thr, "model_bytes": sizes[k],
                             "pipeline_bytes": pipe(c, sizes[k]), "fit_s": fit_s.get(k)}
            json.dump(cache, open(cache_path, "w"), default=float)
        outcomes[u] = {f"{system}|{bname}": {k: v for k, v in st.items() if k != "ranked"}
                       for (system, bname), st in state.items()}
        outcomes[u]["_encoder"] = enc
        json.dump(outcomes, open(out_path, "w"), indent=1, default=float)
        nfb = sum(1 for v in outcomes[u].values() if isinstance(v, dict) and v.get("rank"))
        print(f"{u}: {len(state)} system/budget picks, {nfb} needed a fallback, "
              f"{sum(1 for v in state.values() if v.get('status') != 'ok')} infeasible, "
              f"{time.perf_counter()-t0:.0f}s", flush=True)
        del models
    summarise(sel, cache, outcomes)

def n51_fams():
    return ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode",
            "Worms"] if DS == "unsw" else ["Bot", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack"]

def summarise(sel, cache, outcomes):
    fams = n51_fams()
    out = {}
    for system, by_b in sel.items():
        for bname in by_b:
            res, picks, pipes, models_b = {}, {}, [], []
            infeasible = []
            for u in fams:
                o = outcomes.get(u, {}).get(f"{system}|{bname}")
                if o is None or o.get("status") != "ok":
                    infeasible.append({"fold": u, "status": "not_run" if o is None else o.get("status")})
                    continue
                c = o["chosen"]
                for seed in SEEDS:
                    res.setdefault((system, bname), {}).setdefault(u.lower(), {})[seed] = cache[ckey(u, c, seed)]["eval"]
                picks[u.lower()] = (system, bname, c["rule"])
                pipes += o["pipeline_bytes"]
                models_b += o["model_bytes"]
            feasible = [u for u in fams if u.lower() in picks]
            entry = {"infeasible_folds": infeasible, "complete": not infeasible,
                     "feasible_folds": feasible,
                     "fallbacks": {u: outcomes[u][f"{system}|{bname}"].get("attempts", []) for u in fams
                                   if u in outcomes and outcomes[u].get(f"{system}|{bname}", {}).get("attempts")},
                     "selected": {u: {k: outcomes[u][f"{system}|{bname}"]["chosen"][k]
                                      for k in outcomes[u][f"{system}|{bname}"]["chosen"] if k not in ("inner", "fallback")}
                                  for u in feasible}}
            if feasible:
                t2.FAMILIES = [f.lower() for f in feasible]
                entry["summary"] = t2.summarise(res, picks, SEEDS)
                entry.update(pipeline_bytes_mean=float(np.mean(pipes)), pipeline_bytes_max=float(np.max(pipes)),
                             model_bytes_mean=float(np.mean(models_b)), model_bytes_max=float(np.max(models_b)))
            out.setdefault(system, {})[bname] = entry
    json.dump(out, open(ROOT / "outer_v2.json", "w"), indent=1, default=float)
    print(f"\n{'system':<10}{'budget':<14}{'unk.rec':>9}{'prec':>7}{'atkF1':>7}{'NormFA':>8}{'AUROC':>7}"
          f"{'pipe KB max':>12}  notes")
    for system, by_b in out.items():
        for bname, o in by_b.items():
            note = "" if o["complete"] else f"not feasible/run: {[(x['fold'], x['status']) for x in o['infeasible_folds']]}"
            if o.get("fallbacks"):
                note += f" fallbacks: {sorted(o['fallbacks'])}"
            if "summary" not in o:
                print(f"{system:<10}{bname:<14}  {note}")
                continue
            fa = o["summary"]["0.05"]["family_average"]
            print(f"{system:<10}{bname:<14}{fa['unknown_recall'][0]:>9.1%}{fa['unknown_precision'][0]:>7.1%}"
                  f"{fa['known_attack_macro_f1'][0]:>7.3f}{fa['normal_false_alarm'][0]:>8.2%}"
                  f"{fa['auroc'][0]:>7.3f}{o['pipeline_bytes_max']/1024:>12.0f}  {note}")

if __name__ == "__main__":
    main()
