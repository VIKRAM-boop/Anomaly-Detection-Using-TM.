"""
TM implementation audit: diagnostic experiments on one representative
inner-loop pair per dataset (diag_common.PAIRS; both directions of the pair
are inner folds). Selection always uses the "sel" half of each direction's
pseudo-unknown rows and J at the 5% budget averaged over the two directions
(Phase 6's objective); reported numbers use the "rep" half.

Stages (each writes ~/tm_scratch/audit/<ds>/<stage>.json):

  prep   build the pair with Phase 6's code and write its arrays
  c0     C0: Phase 6's TM grid exactly (1 epoch, clauses x T/clauses,
         s = 5, unweighted, smote/none, <= 10,000 bank positives with random
         negatives, <= 10,000 multi-class rows per class), seed 42. Selected
         per track: "mc" (single-stage multi-class), "banks" (two-stage or
         single-stage over the banks; OpenSATM = two-stage only)
  lc     Task 3 / C2: the C0-selected configuration of each track (and a
         fixed reference, 1000 clauses, T = 250), one run each with
         checkpoints after 1, 2, 5, 10, 20, 50 epochs; every checkpoint
         scored; early stopping on the selection half (see STOP_RULE)

Usage: 72_diagnostics.py <unsw|cic> <stage>
"""
import json
import sys
import time

import numpy as np

import diag_common as dc

SEED = 42
CKPTS = [1, 2, 5, 10, 20, 50]
STOP_RULE = ("checkpoints evaluated in order; training stops at the first checkpoint after which "
             "two consecutive checkpoints fail to raise the selection-half J (5% budget, mean of the "
             "two directions) by more than 0.005; the best checkpoint seen so far is kept (ties: fewer epochs)")
BANK_GRID = [{"clauses": c, "T": max(1, int(round(c * r))), "s": 5.0} for c in (100, 300, 1000, 3000)
             for r in (0.05, 0.25)]
MC_GRID = [{"clauses": c, "T": max(1, int(round(c * r))), "s": 5.0} for c in (300, 1000) for r in (0.05, 0.25)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def score_models(kind, models, D, X_train=None, y_train=None, **kw):
    """Votes on validation and both pseudo-unknown halves, then dc.evaluate."""
    if kind == "banks":
        f = lambda X: dc.bank_votes(models, D, X)
        T = models["normal"]["T"]
    else:
        f = lambda X: dc.votes(models, X)
        T = models["T"]
    Vv = f(D.X_val)
    Vp = {t: {h: f(D.X_pu[t][h]) for h in ("sel", "rep")} for t in D.dirs}
    rows = dc.evaluate(kind, Vv, Vp, T, D, **kw)
    extra = {"clauses": dc.clause_stats(models)}
    if X_train is not None:
        Vt = f(X_train)
        if kind == "banks":
            c = np.clip(Vt, -T, T)
            m = c[..., 1] - c[..., 0]
            pred = np.asarray([D.ni] + D.fams)[m.argmax(1)]
            extra["train_f1_single_banks"] = dc.closed_f1(y_train, pred, [D.ni] + D.fams)
        else:
            extra["train_f1"] = dc.closed_f1(y_train, np.asarray(D.classes)[Vt.argmax(1)], D.classes)
        extra["train_sat"] = float((np.abs(Vt) > T).reshape(len(Vt), -1).any(1).mean())
    return rows, extra


def stage_c0(D):
    jobs, info = [], {}
    for st in ("smote", "none"):
        for ci, cfg in enumerate(BANK_GRID):
            j, inf = dc.bank_jobs(D, ("bank", st, ci), cfg, SEED, [1], st=st)
            jobs += j
            info[f"bank|{st}|{ci}"] = inf
        for ci, cfg in enumerate(MC_GRID):
            src, idx = dc.phase6_mc_idx(D, st, SEED)
            jobs += dc.mc_jobs(D, ("mc", st, ci), cfg, SEED, [1], idx, source=src)
    log(f"c0: {len(jobs)} models")
    res = dc.train(jobs)
    log("trained")
    out = {"grid": {"bank": BANK_GRID, "mc": MC_GRID}, "sample_info": info, "configs": []}
    Xt, yt = D.rows("fit", D.train_eval_idx), D.y_fit[np.sort(D.train_eval_idx)]
    for st in ("smote", "none"):
        for ci, cfg in enumerate(BANK_GRID):
            ms = {k[1]: v["models"][1] for k, v in res.items() if k[0] == ("bank", st, ci)}
            rows, extra = score_models("banks", ms, D, Xt, yt)
            out["configs"].append({"track": "banks", "st": st, "ci": ci, "cfg": cfg, "rows": rows, **extra,
                                   "train_s": sum(v["time"][1] for k, v in res.items() if k[0] == ("bank", st, ci))})
        for ci, cfg in enumerate(MC_GRID):
            r = res[(("mc", st, ci), "mc")]
            rows, extra = score_models("mc", r["models"][1], D, Xt, yt)
            out["configs"].append({"track": "mc", "st": st, "ci": ci, "cfg": cfg, "rows": rows, **extra,
                                   "train_s": r["time"][1], "n_rows": r["n_rows"]})
    log("scored")
    out["selected"] = select_c0(out["configs"])
    for k, v in out["selected"].items():
        log(f"  {k}: J_sel={v['J_sel']:.3f} {v['st']} {v['cfg']} {v['decision']}")
    return out


def select_c0(configs):
    sel = {}
    for track, archs in (("mc", ["single_mc"]), ("banks", ["two_stage", "single_banks"]),
                         ("opensatm", ["two_stage"])):
        best = None
        for c in configs:
            if c["track"] != ("mc" if track == "mc" else "banks"):
                continue
            J, dec = dc.best_decision(c["rows"], archs=archs)
            if dec is not None and (best is None or J > best[0] + 1e-12):
                best = (J, c, dec)
        J, c, dec = best
        sel[track] = {"J_sel": J, "st": c["st"], "ci": c["ci"], "cfg": c["cfg"], "decision": list(dec),
                      "report": dc.summarise(c["rows"], *dec)}
    return sel


def early_stop(curve, eps=0.005):
    """curve: [(epoch, J_sel)] in order -> (best_epoch, stop_epoch)."""
    best_ep, best_J, fails = curve[0][0], curve[0][1], 0
    stop = curve[-1][0]
    for ep, J in curve[1:]:
        if J > best_J + eps:
            best_ep, best_J, fails = ep, J, 0
        else:
            fails += 1
            if fails == 2:
                stop = ep
                break
    return best_ep, stop


def stage_lc(D):
    c0 = json.load(open(D.dir / "c0.json"))["selected"]
    runs = {}
    for track in ("mc", "banks", "opensatm"):
        s = c0[track]
        runs[f"{track}_c0cfg"] = (track, s["st"], s["cfg"], tuple(s["decision"]))
    ref = {"clauses": 1000, "T": 250, "s": 5.0}
    runs["mc_ref"] = ("mc", "none", ref, None)
    runs["banks_ref"] = ("banks", "none", ref, None)
    # identical runs are trained once
    uniq = {}
    for name, (track, st, cfg, dec) in runs.items():
        kind = "mc" if track == "mc" else "banks"
        uniq.setdefault((kind, st, json.dumps(cfg, sort_keys=True)), []).append(name)
    jobs = []
    for (kind, st, cfgs) in uniq:
        cfg = json.loads(cfgs)
        tag = (kind, st, cfgs)
        if kind == "banks":
            jobs += dc.bank_jobs(D, tag, cfg, SEED, CKPTS, st=st)[0]
        else:
            src, idx = dc.phase6_mc_idx(D, st, SEED)
            jobs += dc.mc_jobs(D, tag, cfg, SEED, CKPTS, idx, source=src)
    log(f"lc: {len(jobs)} models x {CKPTS}")
    res = dc.train(jobs)
    log("trained")
    Xt, yt = D.rows("fit", D.train_eval_idx), D.y_fit[np.sort(D.train_eval_idx)]
    out = {"checkpoints": CKPTS, "stop_rule": STOP_RULE, "runs": {}}
    for (kind, st, cfgs), names in uniq.items():
        tag = (kind, st, cfgs)
        per_ep = []
        for ep in CKPTS:
            if kind == "banks":
                ms = {k[1]: v["models"][ep] for k, v in res.items() if k[0] == tag}
                t = sum(v["time"][ep] for k, v in res.items() if k[0] == tag)
            else:
                ms = res[(tag, "mc")]["models"][ep]
                t = res[(tag, "mc")]["time"][ep]
            rows, extra = score_models(kind, ms, D, Xt, yt)
            per_ep.append({"epoch": ep, "train_s": t, "rows": rows, **extra})
            log(f"  {kind} {st} {cfgs} ep{ep} scored")
        for name in names:
            track, _, cfg, dec = runs[name]
            archs = {"mc": ["single_mc"], "banks": ["two_stage", "single_banks"], "opensatm": ["two_stage"]}[track]
            if dec is None:                       # reference runs: decision chosen at epoch 1
                dec = dc.best_decision(per_ep[0]["rows"], archs=archs)[1]
            curve = [(p["epoch"], dc.score_of(p["rows"], mech=dec[0], arch=dec[1], rule=dec[2])) for p in per_ep]
            best_ep, stop_ep = early_stop(curve)
            # decision re-selected per checkpoint as well (for information)
            redec = [dc.best_decision(p["rows"], archs=archs) for p in per_ep]
            out["runs"][name] = {
                "track": track, "st": st, "cfg": cfg, "decision": list(dec),
                "curve_J_sel": curve, "best_epoch": best_ep, "stop_epoch": stop_ep,
                "curve_best_decision": [(p["epoch"], J, list(d)) for p, (J, d) in zip(per_ep, redec)],
                "per_epoch": [{"epoch": p["epoch"], "train_s": p["train_s"], "clauses": p["clauses"],
                               "train_f1": p.get("train_f1", p.get("train_f1_single_banks")),
                               "train_sat": p["train_sat"],
                               "report": dc.summarise(p["rows"], *dec),
                               "select": dc.summarise(p["rows"], *dec, half="sel")} for p in per_ep]}
            log(f"  {name}: J_sel by epoch {[(e, round(j, 3)) for e, j in curve]} -> best {best_ep} (stop {stop_ep})")
        out["rows"] = out.get("rows", {})
        out["rows"][f"{kind}|{st}|{cfgs}"] = [{"epoch": p["epoch"], "rows": p["rows"]} for p in per_ep]
    return out


# ======================= trees (C6 / C7, Task 4.1) =======================

def fit_trees(D, pos_in_cap, rep, seeds=(SEED,), grids=None):
    """RF and XGBoost (Phase 6 grids) on cap-set positions `pos_in_cap`,
    boolean (the TM's literals) or continuous features; every config scored.
    Returns {"rf"|"xgb": [{"cfg", "rows", "size", "fit_s", "seed"}]}."""
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    m = dc.n51()
    grids = grids or {"rf": m.RF_GRID, "xgb": m.XGB_GRID}
    yc = D.y_fit[D.cap][pos_in_cap]
    if rep == "boolean":
        Xf = dc.load_rows(D.dir, "X_fit", D.cap[pos_in_cap]).astype(np.float32)   # same order as yc
        Xv = D.X_val.astype(np.float32)
        Xp = {t: {h: D.X_pu[t][h].astype(np.float32) for h in ("sel", "rep")} for t in D.dirs}
    else:
        Xf = np.load(D.dir / "C_cap.npy", mmap_mode="r")[pos_in_cap]
        Xv = np.load(D.dir / "C_val.npy")
        Xp = D.C_pu
    classes = sorted(np.unique(yc).tolist())
    enc = {c: i for i, c in enumerate(classes)}
    ye = np.array([enc[c] for c in yc])
    w = len(ye) / (len(classes) * np.bincount(ye))
    out = {"rf": [], "xgb": []}
    for seed in seeds:
        for kind in ("rf", "xgb"):
            for p in grids[kind]:
                t0 = time.perf_counter()
                if kind == "rf":
                    mdl = RandomForestClassifier(random_state=seed, n_jobs=8, **p).fit(Xf, yc)
                    size = m.packed_bytes(m.rf_compact(mdl))
                    cl = mdl.classes_
                else:
                    mdl = XGBClassifier(random_state=seed, n_jobs=8, tree_method="hist", eval_metric="mlogloss",
                                        **p).fit(Xf, ye, sample_weight=w[ye])
                    size = m.packed_bytes(m.xgb_compact(mdl))
                    cl = classes
                fit_s = time.perf_counter() - t0
                Pv = mdl.predict_proba(Xv)
                Pp = {t: {h: mdl.predict_proba(Xp[t][h]) for h in ("sel", "rep")} for t in D.dirs}
                out[kind].append({"cfg": p, "seed": seed, "size": size, "fit_s": fit_s,
                                  "rows": dc.tree_rows(Pv, Pp, cl, D)})
    return out


def best_tree(entries):
    """Best (cfg, rule) by selection-half J."""
    best = None
    for e in entries:
        for rule in ("global", "margin"):
            J = dc.score_of(e["rows"], rule=rule)
            if best is None or J > best[0]:
                best = (J, e, rule)
    J, e, rule = best
    return {"J_sel": J, "cfg": e["cfg"], "rule": rule, "size": e["size"],
            "report": dc.summarise([dict(r, mech="-", arch="-") for r in e["rows"]], "-", "-", rule)}


# ======================= Task 4 (data) =======================

def track_cfg(D, track):
    c0 = json.load(open(D.dir / "c0.json"))["selected"][track]
    lc = json.load(open(D.dir / "lc.json"))["runs"][f"{track}_c0cfg"]
    return c0, lc["best_epoch"], tuple(c0["decision"])


def ckpts_upto(e):
    """Checkpoints up to twice the learning-curve optimum (50 only if the
    curve peaked there)."""
    return [c for c in [1, 2, 5, 10, 20, 50] if c <= max(e, 2) * 2 and (c < 50 or e >= 50)] or [1]


def eval_ckpts(kind, res, tag, ckpts, D, dec, archs, Xt=None, yt=None):
    """Score every checkpoint of one trained model set; early stopping on
    the decision `dec` (selection half). Returns summary dict."""
    per = []
    for ep in ckpts:
        if kind == "banks":
            ms = {k[1]: v["models"][ep] for k, v in res.items() if k[0] == tag}
            t = sum(v["time"][ep] for k, v in res.items() if k[0] == tag)
        else:
            ms = res[(tag, "mc")]["models"][ep]
            t = res[(tag, "mc")]["time"][ep]
        rows, extra = score_models(kind, ms, D, Xt, yt)
        per.append({"epoch": ep, "train_s": t, "rows": rows, "extra": extra, "models": ms})
    curve = [(p["epoch"], dc.score_of(p["rows"], mech=dec[0], arch=dec[1], rule=dec[2])) for p in per]
    best_ep, stop_ep = early_stop(curve)
    bp = next(p for p in per if p["epoch"] == best_ep)
    redec = dc.best_decision(bp["rows"], archs=archs)
    return {"curve_J_sel": curve, "best_epoch": best_ep, "stop_epoch": stop_ep, "train_s": bp["train_s"],
            "clauses": bp["extra"]["clauses"], "train_f1": bp["extra"].get("train_f1", bp["extra"].get(
                "train_f1_single_banks")), "train_sat": bp["extra"].get("train_sat"),
            "J_sel_fixed_decision": dict(curve)[best_ep], "report_fixed_decision": dc.summarise(bp["rows"], *dec),
            "best_decision": list(redec[1]), "J_sel_best_decision": redec[0],
            "report_best_decision": dc.summarise(bp["rows"], *redec[1]),
            "size_compact": dc.n51().packed_bytes(dc.n51().tm_compact(
                list(bp["models"].values()) if kind == "banks" else [bp["models"]])),
            "_rows": bp["rows"]}


def stage_data(D):
    out = {"sizes": {}, "neg_modes": {}, "matched": {}}
    Xt, yt = D.rows("fit", D.train_eval_idx), D.y_fit[np.sort(D.train_eval_idx)]
    full = np.arange(len(D.y_fit))
    jobs, meta = [], {}
    # ---- 4.2 training-data sensitivity (TM), real rows of the whole fit period
    for track in ("mc", "banks"):
        c0, E, dec = track_cfg(D, track)
        ck = ckpts_upto(E)
        for cap in (5000, 10000, 20000, 50000, None):
            for bal in (("none", "ros") if track == "mc" else ("undersample",)):
                if cap is None and bal == "ros":
                    continue                     # infeasible: see "ros_all_estimate"
                tag = ("size", track, str(cap), bal)
                rng = np.random.default_rng(SEED)
                if track == "mc":
                    idx = dc.per_class_cap(D.y_fit, cap, rng, D.classes)
                    n_unique = len(idx)
                    if bal == "ros":
                        idx = dc.oversample(idx, D.y_fit, rng, target=cap if cap else None)
                    jobs += dc.mc_jobs(D, tag, c0["cfg"], SEED, ck, idx, source="fit")
                    meta[tag] = {"n_unique": int(n_unique), "n_rows": int(len(idx)),
                                 "per_class_unique": {int(c): int(min(cap or 10**9, (D.y_fit == c).sum()))
                                                      for c in D.classes}}
                else:
                    j, inf = dc.bank_jobs(D, tag, c0["cfg"], SEED, ck, max_pos=cap,
                                          base=("fit", full, D.y_fit))
                    jobs += j
                    meta[tag] = inf
    # ---- 4.3 negative sampling in binary banks (Phase 6's capped set and cap)
    c0b, Eb, decb = track_cfg(D, "banks")
    for mode in ("random", "proportional", "stratified", "balanced_attack"):
        tag = ("neg", "banks", mode)
        j, inf = dc.bank_jobs(D, tag, c0b["cfg"], SEED, ckpts_upto(Eb), st="none", neg_mode=mode)
        jobs += j
        meta[tag] = inf
    # ---- C3: TM on exactly the trees' observations (the capped real rows)
    pos_all = np.arange(len(D.cap))
    c0m, Em, decm = track_cfg(D, "mc")
    for bal in ("none", "ros"):
        tag = ("c3", "mc", bal)
        rng = np.random.default_rng(SEED)
        idx = D.cap if bal == "none" else D.cap[dc.oversample(pos_all, D.y_fit[D.cap], rng)]
        jobs += dc.mc_jobs(D, tag, c0m["cfg"], SEED, ckpts_upto(Em), idx, source="fit")
        meta[tag] = {"n_unique": int(len(D.cap)), "n_rows": int(len(idx))}
    for bal in ("undersample", "oversample"):
        tag = ("c3", "banks", bal)
        j, inf = dc.bank_jobs(D, tag, c0b["cfg"], SEED, ckpts_upto(Eb), st="none", max_pos=None,
                              neg_mode="all" if bal == "oversample" else "random", balance=bal)
        jobs += j
        meta[tag] = inf
    log(f"data: {len(jobs)} models")
    res = dc.train(jobs)
    log("trained")
    tags = sorted({k[0] for k in res}, key=str)
    for tag in tags:
        kind = "mc" if tag[1] == "mc" else "banks"
        track = tag[1]
        c0, E, dec = track_cfg(D, track)
        archs = ["single_mc"] if kind == "mc" else ["two_stage", "single_banks"]
        ck = sorted(next(iter(v["models"] for k, v in res.items() if k[0] == tag)).keys())
        r = eval_ckpts(kind, res, tag, ck, D, dec, archs, Xt, yt)
        r["sample"] = meta[tag]
        r["n_rows_trained"] = sum(v["n_rows"] for k, v in res.items() if k[0] == tag)
        r["n_unique_trained"] = sum(v["n_unique"] for k, v in res.items() if k[0] == tag)
        rows = r.pop("_rows")
        if tag[0] == "c3":
            out["matched"][f"tm_{tag[1]}_{tag[2]}"] = {**r, "rows": rows}
        elif tag[0] == "size":
            out["sizes"][f"{tag[1]}|{tag[2]}|{tag[3]}"] = r
        else:
            out["neg_modes"][tag[2]] = r
        log(f"  {tag}: best ep {r['best_epoch']} J_sel {r['J_sel_fixed_decision']:.3f} "
            f"rep J5 {r['report_fixed_decision']['0.05'].get('J', float('nan')):.3f} train {r['train_s']:.0f}s")
    # infeasibility estimate for oversampling the whole fit period
    def _rate(v):
        e = max(v["time"])
        return v["n_rows"] * e / max(v["time"][e], 1e-9)
    rate = float(np.median([_rate(v) for k, v in res.items() if k[0][0] == "size" and k[0][1] == "mc"]))
    big = max(int((D.y_fit == c).sum()) for c in D.classes)
    out["ros_all_estimate"] = {"rows_per_epoch": big * len(D.classes), "rows_per_s_single_process": float(rate),
                               "hours_per_epoch": big * len(D.classes) / rate / 3600}
    # ---- C3 selection + trees on the same observations (C6 boolean, C7 continuous)
    out["matched"]["trees_boolean"] = fit_trees(D, pos_all, "boolean")
    out["matched"]["trees_continuous"] = fit_trees(D, pos_all, "continuous")
    # trees on the TM's Phase 6 multi-class sample (<= 10,000 per class, 'none')
    src, idx10 = dc.phase6_mc_idx(D, "none", SEED)
    pos10 = np.searchsorted(np.sort(D.cap), idx10)
    pos10 = np.argsort(D.cap)[pos10]
    assert (D.cap[pos10] == idx10).all()
    out["matched"]["trees_boolean_tm10k"] = fit_trees(D, pos10, "boolean")
    for k in ("trees_boolean", "trees_continuous", "trees_boolean_tm10k"):
        for kind in ("rf", "xgb"):
            b = best_tree(out["matched"][k][kind])
            out["matched"][f"{k}_{kind}_best"] = b
            log(f"  {k} {kind}: J_sel {b['J_sel']:.3f} rep J5 {b['report']['0.05']['J']:.3f} {b['cfg']} {b['rule']}")
    # C3 choice per track by selection-half J (fixed C0 decision)
    for track, opts in (("mc", ("none", "ros")), ("banks", ("undersample", "oversample"))):
        sc = {o: out["matched"][f"tm_{track}_{o}"]["J_sel_fixed_decision"] for o in opts}
        out["matched"][f"c3_{track}"] = max(sc, key=sc.get)
    for k in list(out["matched"]):
        if k.startswith("tm_"):
            out["matched"][k].pop("rows", None)
    return out


# ======================= Task 5 (hyperparameters) =======================

def c3_jobs(D, track, cfg, seed, ck, choice):
    tag = ("hp", track, json.dumps(cfg, sort_keys=True))
    if track == "mc":
        rng = np.random.default_rng(seed)
        idx = D.cap if choice == "none" else D.cap[dc.oversample(np.arange(len(D.cap)), D.y_fit[D.cap], rng)]
        return dc.mc_jobs(D, tag, cfg, seed, ck, idx, source="fit"), tag
    j, _ = dc.bank_jobs(D, tag, cfg, seed, ck, st="none", max_pos=None,
                        neg_mode="all" if choice == "oversample" else "random", balance=choice)
    return j, tag


def stage_hp(D):
    data = json.load(open(D.dir / "data.json"))
    out = {"steps": {}}
    Xt, yt = D.rows("fit", D.train_eval_idx), D.y_fit[np.sort(D.train_eval_idx)]
    for track in ("mc", "banks"):
        c0, E, dec = track_cfg(D, track)
        choice = data["matched"][f"c3_{track}"]
        ck = ckpts_upto(max(E, data["matched"][f"tm_{track}_{choice}"]["best_epoch"]))
        kind = "mc" if track == "mc" else "banks"
        archs = ["single_mc"] if kind == "mc" else ["two_stage", "single_banks"]
        base = dict(c0["cfg"])
        steps = []

        def run(cfgs, label):
            jobs, tags = [], []
            for cfg in cfgs:
                j, tag = c3_jobs(D, track, cfg, SEED, ck, choice)
                jobs += j
                tags.append((cfg, tag))
            res = dc.train(jobs)
            rs = []
            for cfg, tag in tags:
                r = eval_ckpts(kind, res, tag, ck, D, dec, archs, Xt, yt)
                rows = r.pop("_rows")
                # clause activation frequency on validation (share of clauses firing per row)
                r["cfg"] = cfg
                rs.append(r)
                log(f"  {track} {label} {cfg}: ep {r['best_epoch']} J_sel {r['J_sel_fixed_decision']:.3f} "
                    f"lits {r['clauses']['mean_literals']:.1f} sat {r['train_sat']:.2f}")
            steps.append({"step": label, "results": rs})
            return max(rs, key=lambda r: r["J_sel_fixed_decision"])["cfg"]
        # 5.1 specificity, everything else as C3
        best = run([{**base, "s": s} for s in (2.0, 3.0, 5.0, 10.0, 15.0)], "specificity")
        # 5.2 weighted vs unweighted clauses at the chosen s
        best = run([{**best, "weighted": w} for w in (False, True)], "weighted")
        # 5.3 clause number and voting threshold (T / clauses) at the chosen s / weighting
        best = run([{**best, "clauses": c, "T": max(1, int(round(c * r)))} for c in (300, 1000, 3000)
                    for r in (0.05, 0.25, 0.5)], "clauses_T")
        out["steps"][track] = {"choice": choice, "checkpoints": ck, "steps": steps, "c4_cfg": best}
        log(f"  {track}: C4 config {best}")
    return out


# ======================= Task 6.3 (rejection orderings) + C5 =======================

def stage_gate(D):
    hp = json.load(open(D.dir / "hp.json"))
    data = json.load(open(D.dir / "data.json"))
    out = {}
    Xt, yt = D.rows("fit", D.train_eval_idx), D.y_fit[np.sort(D.train_eval_idx)]
    # same trained models for every ordering: C0 banks (Phase 6) and C4 banks
    c0, E, dec = track_cfg(D, "banks")
    jobs = dc.bank_jobs(D, ("g", "c0"), c0["cfg"], SEED, [1], st=c0["st"])[0]
    s4 = hp["steps"]["banks"]
    best4 = max(s4["steps"][-1]["results"], key=lambda r: r["J_sel_fixed_decision"])
    j4, tag4 = c3_jobs(D, "banks", s4["c4_cfg"], SEED, [best4["best_epoch"]], s4["choice"])
    jobs += j4
    res = dc.train(jobs)
    for name, tag, ep in (("c0_models", ("g", "c0"), 1), ("c4_models", tag4, best4["best_epoch"])):
        ms = {k[1]: v["models"][ep] for k, v in res.items() if k[0] == tag}
        rows, extra = score_models("banks", ms, D, Xt, yt, alt_gates=True)
        summ = {}
        for (mech, arch, rule) in sorted({(r["mech"], r["arch"], r["rule"]) for r in rows}):
            summ[f"{mech}|{arch}|{rule}"] = {"J_sel": dc.score_of(rows, mech=mech, arch=arch, rule=rule),
                                            "report": dc.summarise(rows, mech, arch, rule),
                                            "select": dc.summarise(rows, mech, arch, rule, half="sel")}
        Jb, decb = dc.best_decision(rows)
        Jg, decg = dc.best_decision(rows, archs=["two_stage"])
        out[name] = {"orderings": summ, "best_any": [Jb, list(decb)], "best_two_stage": [Jg, list(decg)]}
        log(f"  {name}: best any {decb} J_sel {Jb:.3f}; best two-stage {decg} J_sel {Jg:.3f}")
    return out


# ======================= Task 10 (ladder, five seeds) =======================

SEEDS5 = [7, 42, 99, 1234, 2024]


def stage_ladder(D):
    lc = json.load(open(D.dir / "lc.json"))
    data = json.load(open(D.dir / "data.json"))
    hp = json.load(open(D.dir / "hp.json"))
    gate = json.load(open(D.dir / "gate.json"))
    out = {"steps": {}, "seeds": SEEDS5}
    spec = {}
    for track in ("mc", "banks"):
        c0, E, dec = track_cfg(D, track)
        ch = data["matched"][f"c3_{track}"]
        E3 = data["matched"][f"tm_{track}_{ch}"]["best_epoch"]
        s4 = hp["steps"][track]
        best4 = max(s4["steps"][-1]["results"], key=lambda r: r["J_sel_fixed_decision"])
        spec[(track, "C0")] = ("p6", c0["st"], c0["cfg"], 1, dec)
        spec[(track, "C2")] = ("p6", c0["st"], c0["cfg"], E, dec)
        spec[(track, "C3")] = ("c3", ch, c0["cfg"], E3, dec)
        spec[(track, "C4")] = ("c3", ch, s4["c4_cfg"], best4["best_epoch"], dec)
        if track == "banks":
            spec[(track, "C5")] = ("c3", ch, s4["c4_cfg"], best4["best_epoch"],
                                   tuple(gate["c4_models"]["best_any"][1]))
        else:
            spec[(track, "C5")] = ("c3", ch, s4["c4_cfg"], best4["best_epoch"], tuple(best4["best_decision"]))
    # also the OpenSATM (two-stage) reference decision for the banks track
    c0o = json.load(open(D.dir / "c0.json"))["selected"]["opensatm"]
    spec[("opensatm", "C0")] = ("p6", c0o["st"], c0o["cfg"], 1, tuple(c0o["decision"]))
    jobs, tags = [], {}
    for (track, step), (src, st, cfg, ep, dec) in spec.items():
        kind = "mc" if track == "mc" else "banks"
        for seed in SEEDS5:
            tag = ("L", track, step, seed)
            if src == "p6":
                if kind == "banks":
                    jobs += dc.bank_jobs(D, tag, cfg, seed, [ep], st=st)[0]
                else:
                    s_, idx = dc.phase6_mc_idx(D, st, seed)
                    jobs += dc.mc_jobs(D, tag, cfg, seed, [ep], idx, source=s_)
            else:
                j, _ = c3_jobs(D, "mc" if kind == "mc" else "banks", cfg, seed, [ep], st)
                jobs += [((tag, jj[0][1]),) + jj[1:] for jj in j]
            tags[tag] = (kind, ep, dec)
    log(f"ladder: {len(jobs)} models")
    res = dc.train(jobs)
    log("trained")
    for tag, (kind, ep, dec) in tags.items():
        if kind == "banks":
            ms = {k[1]: v["models"][ep] for k, v in res.items() if k[0] == tag}
            t = sum(v["time"][ep] for k, v in res.items() if k[0] == tag)
            size = dc.n51().packed_bytes(dc.n51().tm_compact(list(ms.values())))
        else:
            ms = res[(tag, "mc")]["models"][ep]
            t = res[(tag, "mc")]["time"][ep]
            size = dc.n51().packed_bytes(dc.n51().tm_compact([ms]))
        rows, extra = score_models(kind, ms, D, alt_gates=(kind == "banks" and dec[1].startswith("gate:")))
        key = f"{tag[1]}|{tag[2]}"
        out["steps"].setdefault(key, {"decision": list(dec), "epochs": ep, "seeds": {}})
        out["steps"][key]["seeds"][str(tag[3])] = {"report": dc.summarise(rows, *dec), "train_s": t,
                                                  "size_compact": size, "clauses": extra["clauses"]}
    # C6 / C7: trees on the C3 observations, best configs from the data stage, five seeds
    pos_all = np.arange(len(D.cap))
    for step, rep, key in (("C6", "boolean", "trees_boolean"), ("C7", "continuous", "trees_continuous")):
        for kind in ("rf", "xgb"):
            b = data["matched"][f"{key}_{kind}_best"]
            tr = fit_trees(D, pos_all, rep, seeds=SEEDS5, grids={"rf": [b["cfg"]] if kind == "rf" else [],
                                                                 "xgb": [b["cfg"]] if kind == "xgb" else []})
            out["steps"][f"{kind}|{step}"] = {"decision": ["-", "-", b["rule"]], "cfg": b["cfg"], "seeds": {
                str(e["seed"]): {"report": dc.summarise([dict(r, mech="-", arch="-") for r in e["rows"]],
                                                        "-", "-", b["rule"]),
                                 "train_s": e["fit_s"], "size_compact": e["size"]} for e in tr[kind]}}
    # mean +/- sd over seeds
    for key, v in out["steps"].items():
        agg = {}
        for b in ("0.01", "0.05", "0.1"):
            mets = [s["report"].get(b, {}) for s in v["seeds"].values()]
            agg[b] = {k: [float(np.nanmean([m[k] for m in mets if k in m])),
                          float(np.nanstd([m[k] for m in mets if k in m]))]
                      for k in (mets[0].keys() if mets and mets[0] else [])}
        v["mean_sd"] = agg
        v["train_s_mean"] = float(np.mean([s["train_s"] for s in v["seeds"].values()]))
        v["size_mean"] = float(np.mean([s["size_compact"] for s in v["seeds"].values()]))
        j = agg.get("0.05", {}).get("J", [float("nan")] * 2)
        rec = agg.get("0.05", {}).get("pu_recall", [float("nan")] * 2)
        log(f"  {key:16s} J5 {j[0]:.3f}±{j[1]:.3f} pu_rec {rec[0]:.3f}±{rec[1]:.3f}")
    return out


def main():
    ds, stage = sys.argv[1], sys.argv[2]
    if stage == "prep":
        meta = dc.prep(ds)
        log(json.dumps({k: v for k, v in meta.items() if k != "names"}))
        return
    D = dc.Data(ds)
    t0 = time.perf_counter()
    out = {"c0": stage_c0, "lc": stage_lc, "data": stage_data, "hp": stage_hp, "gate": stage_gate,
           "ladder": stage_ladder}[stage](D)
    out["elapsed_s"] = time.perf_counter() - t0
    json.dump(out, open(D.dir / f"{stage}.json", "w"), default=float)
    log(f"wrote {D.dir / (stage + '.json')} in {out['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
