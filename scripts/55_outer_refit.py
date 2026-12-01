"""
Phase 6, Tasks 1 and 3: refit the nested-selected configurations on the
outer folds and evaluate them ONCE on the outer test.

For every system (TM, OpenSATM, RF, XGBoost), size budget and outer family
u, 54_nested_select.py chose one configuration from inner results only.
That configuration is trained on u's outer fit data with seeds 7, 42 and
1234 (the recipe it was selected under: banks <= 10,000 positives, multi-
class TM <= 10,000 rows per class, trees on the capped real rows), its
thresholds are calibrated on u's known validation rows at 1/5/10%, and it
is scored on u's test rows with Phase 5's metric code (30's evaluate /
summarise). Identical (u, configuration, seed) models are trained once and
shared across systems and budgets. The compact pipeline size of every
refitted model is recorded, so a budget violation would be visible.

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

SEEDS = [7, 42, 1234]
UNK = 99
ROOT = n51.OUT / DS

def mkey(s):
    """Model identity (what has to be trained), independent of the rule."""
    if "arch" in s:
        kind = "mc" if s["family"] == "mc" else "bank"
        return (kind, s["resampling"], s["cfg"]["clauses"], s["cfg"]["T"])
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
        kind, st, C, T = key
        if st not in D:
            D[st] = tm_data(u, st)
        X, y, ni = D[st]["X_fit"], D[st]["y_fit"], D[st]["ni"]
        fams = sorted(set(np.unique(y).tolist()) - {ni})
        cfg = {"clauses": C, "T": T, "s": 5.0, "epochs": 1}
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
        from tmu.tsetlin_machine import TMClassifier
        _, k, cfg, X, y, seed = job
        np.random.seed(seed)
        tm = TMClassifier(number_of_clauses=int(cfg["clauses"]), T=int(cfg["T"]), s=float(cfg["s"]),
                          weighted_clauses=False)
        tm.fit(np.ascontiguousarray(X, dtype=np.uint32), y.astype(np.uint32))
        return ("MCS", k), tm_fast.extract_tm(tm)
    key, Xb, yb, cfg, seed = job
    return key, banks._train_one((key, Xb, yb, cfg, seed, None, None))[1][1]

# ---------------- decisions ----------------

def tm_decisions(sel, model, classes_or_order, Dst):
    """Calibrate on outer validation, apply to outer test; one rule."""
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
    fams = [c for c in classes if c != ni]
    rr = "margin" if rule == "relmargin" else rule
    dec = {}
    if arch == "two_stage":
        r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": fams,
             "meta": {"normal_idx": ni, "unknown_label": UNK}}
        cal = (n51.RelCal if rule == "relmargin" else n51.ev.Calibrated)(r)
        for b in t2.BUDGETS:
            thr = cal.calibrate(rr, b)
            vp, _ = cal.predict(rr, vs[:, 0], vs[:, 1:], thr)
            tp, nov = cal.predict(rr, ts[:, 0], ts[:, 1:], thr)
            dec[(rule, t2.bkey(b))] = (vp, None, tp, nov)
    else:
        sgl = (n51.RelSingle if rule == "relmargin" else n51.ss.SingleStage)(classes, vs, y_val, UNK)
        for b in t2.BUDGETS:
            thr = sgl.calibrate(rr, b)
            vp, _ = sgl.predict(rr, vs, thr)
            tp, nov = sgl.predict(rr, ts, thr)
            dec[(rule, t2.bkey(b))] = (vp, None, tp, nov)
    return t2.evaluate(dec, y_val, y_test, ni, fams, classes)

def tree_fit_eval(u, s, seed, cache_data):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    rep = s["repr"]
    if rep not in cache_data:
        cache_data[rep] = tree_data(u, rep)
    Xf, yf, Xv, yv, Xt, yt = cache_data[rep]
    names = json.load(open(DATA / f"openset_medium_{u.lower()}" / "meta.json"))["all_class_names"]
    ni = names.index("Normal")
    classes = sorted(np.unique(yf).tolist())
    fams = [c for c in classes if c != ni]
    t0 = time.perf_counter()
    if s["model"] == "rf":
        m = RandomForestClassifier(random_state=seed, n_jobs=n51.TREE_JOBS, **s["cfg"]).fit(Xf, yf)
        pv, pt = m.predict_proba(Xv), m.predict_proba(Xt)
        size = n51.packed_bytes(n51.rf_compact(m))
    else:
        enc = {c: i for i, c in enumerate(classes)}
        ye = np.array([enc[c] for c in yf])
        w = len(ye) / (len(classes) * np.bincount(ye))
        m = XGBClassifier(random_state=seed, n_jobs=n51.TREE_JOBS, tree_method="hist", eval_metric="mlogloss",
                          **s["cfg"]).fit(Xf, ye, sample_weight=w[ye])
        pv, pt = m.predict_proba(Xv), m.predict_proba(Xt)
        size = n51.packed_bytes(n51.xgb_compact(m))
    cl = np.asarray(classes)
    def z(P):
        o = np.argsort(-P, 1)[:, :2]
        return np.take_along_axis(P, o, 1), cl[o[:, 0]]
    vt_, va_ = z(pv)
    tt_, ta_ = z(pt)
    dec_all = t2.tree_rules({"val_top": vt_, "val_arg": va_, "test_top": tt_, "test_arg": ta_}, seed)
    dec = {k: v for k, v in dec_all.items() if k[0] == s["rule"]}
    return t2.evaluate(dec, yv, yt, ni, fams, classes), size, time.perf_counter() - t0

def main():
    sel = json.load(open(ROOT / "selection.json"))["selection"]
    fams = sys.argv[2:] or n51_fams()
    cache_path = ROOT / "outer_cache.json"
    cache = json.load(open(cache_path)) if cache_path.exists() else {}
    for u in fams:
        t0 = time.perf_counter()
        picks = {}
        for system, by_b in sel.items():
            for bname, by_u in by_b.items():
                s = by_u.get(u)
                if s is not None:
                    picks[(system, bname)] = s
        need_tm = sorted({mkey(s) for s in picks.values() if "arch" in s})
        # TM: train every needed model once
        todo = [k for k in need_tm if not all(any(c.startswith(f"{u}|{json.dumps(list(k))}|{sd}|") for c in cache)
                                               for sd in SEEDS)]
        if todo:
            trained, D = train_tm(u, todo)
        else:
            trained, D = {}, {}
        for (system, bname), s in picks.items():
            for seed in SEEDS:
                ck = f"{u}|{json.dumps(list(mkey(s)))}|{seed}|{s.get('arch', s.get('model'))}|{s.get('mech', '')}|{s['rule']}"
                if ck in cache:
                    continue
                if "arch" in s:
                    k = mkey(s)
                    st = s["resampling"]
                    if st not in D:
                        D[st] = tm_data(u, st)
                    model, cls_or_order = trained[(k, seed)]
                    ev_ = tm_decisions(s, model, cls_or_order, D[st])
                    ms = [model] if s["family"] == "mc" else [model[n] for n in cls_or_order]
                    cache[ck] = {"eval": ev_, "size_compact": n51.packed_bytes(n51.tm_compact(ms))}
                else:
                    if "_trees" not in D:
                        D["_trees"] = {}
                    ev_, size, secs = tree_fit_eval(u, s, seed, D["_trees"])
                    cache[ck] = {"eval": ev_, "size_compact": size, "fit_s": secs}
                json.dump(cache, open(cache_path, "w"), default=float)
        print(f"{u}: {len(picks)} picks, {len(todo)} TM models trained, {time.perf_counter()-t0:.0f}s", flush=True)
    summarise(sel, cache)

def n51_fams():
    return ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode",
            "Worms"] if DS == "unsw" else ["Bot", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack"]

def summarise(sel, cache):
    fams = n51_fams()
    out = {}
    for system, by_b in sel.items():
        for bname, by_u in by_b.items():
            if any(by_u.get(u) is None for u in fams):
                out.setdefault(system, {})[bname] = {"note": "some folds have no candidate within budget"}
                continue
            res, picks, sizes = {}, {}, []
            ok = True
            for u in fams:
                s = by_u[u]
                for seed in SEEDS:
                    ck = f"{u}|{json.dumps(list(mkey(s)))}|{seed}|{s.get('arch', s.get('model'))}|{s.get('mech', '')}|{s['rule']}"
                    if ck not in cache:
                        ok = False
                        continue
                    res.setdefault((system, bname), {}).setdefault(u.lower(), {})[seed] = cache[ck]["eval"]
                    sizes.append(cache[ck]["size_compact"])
                picks[u.lower()] = (system, bname, s["rule"])
            if not ok:
                continue
            t2.FAMILIES = [f.lower() for f in fams]
            summ = t2.summarise(res, picks, SEEDS)
            out.setdefault(system, {})[bname] = {
                "summary": summ, "model_size_compact_mean": float(np.mean(sizes)),
                "model_size_compact_max": float(np.max(sizes)),
                "selected": {u: {k: by_u[u][k] for k in by_u[u] if k not in ("inner",)} for u in fams}}
    json.dump(out, open(ROOT / "outer.json", "w"), indent=1, default=float)
    print(f"\n{'system':<12}{'budget':<14}{'unk.rec':>9}{'prec':>7}{'atkF1':>7}{'NormFA':>8}{'AUROC':>7}{'size KB':>9}")
    for system, by_b in out.items():
        for bname, o in by_b.items():
            if "summary" not in o or "0.05" not in o["summary"]:
                print(f"{system:<12}{bname:<14}  {o.get('note', 'incomplete')}")
                continue
            fa = o["summary"]["0.05"]["family_average"]
            print(f"{system:<12}{bname:<14}{fa['unknown_recall'][0]:>9.1%}{fa['unknown_precision'][0]:>7.1%}"
                  f"{fa['known_attack_macro_f1'][0]:>7.3f}{fa['normal_false_alarm'][0]:>8.2%}"
                  f"{fa['auroc'][0]:>7.3f}{o['model_size_compact_mean']/1024:>9.0f}")

if __name__ == "__main__":
    main()
