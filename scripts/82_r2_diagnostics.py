"""
TM implementation audit, revision 2: diagnostic experiments on several inner
attack-family pairs per dataset, with the corrected implementation
(openset_core; TM_IMPLEMENTATION_AUDIT.md revision 2, Tasks 3-10).

Pairs (PAIRS below): the revision-1 pair plus pairs chosen by a documented,
validation-only criterion (see PAIR_RULE). Every quantity is computed from
inner-loop data of the pair; no outer test row is read. Known validation rows
are split into cal / rep halves and pseudo-unknown rows into sel / rep halves
(diag_r2): fitting, calibration and selection use cal + sel; reported numbers
use rep + rep.

Stages (each writes ~/tm_scratch/audit/r2/<ds>/<pair>/<stage>.json):

  prep    build the pair with Phase 6's code (diag_common.prep)
  grid    Phase 6's TM grid (1 epoch, seed 42, Phase 6 samples) and Phase
          6's tree grids (capped rows, balanced class weights): every
          configuration scored with every score mechanism and decision
          mechanism; selection per track (mc, banks, opensatm = two-stage
          only, rf, xgb x boolean / continuous); Task 3 / 4 effects of the
          original score perturbation and standardisation on every TM model;
          Task 5 bank score statistics; Task 9 decision mechanisms
  epochs  the grid-selected configuration of each TM track, checkpoints after
          1, 2, 5, 10, 20 epochs, every checkpoint scored; the epoch is chosen
          by STOP_RULE on the selection half
  hp      validation-selected TM hyper-parameters per track (coordinate
          search: s, then weighting, then clauses x T), Phase 6 samples, the
          epochs stage's checkpoints; the decision is re-selected per config
  final   Tasks 7 and 10: the controlled comparison. One balanced training
          sample S (identical observations, identical multiplicities, saved
          indices) for TM multi-class, TM banks (one-vs-rest on S), RF and
          XGBoost (boolean and continuous, no class weighting); three seeds;
          per system the decision chosen on seed 42's selection half; plus the
          same systems on their model-specific Phase 6 samples (reported
          separately, not as a matched comparison); native tmu closed-set
          predictions of the multi-class TM as the closed-set reference

Usage: 82_r2_diagnostics.py <unsw|cic> <pairA> <pairB> <stage>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import diag_common as dc
import diag_r2 as r2

AUD = Path.home() / "tm_scratch" / "audit" / "r2"
PAIR_RULE = ("Pairs: the revision-1 pair plus new pairs chosen from Phase 6's stored INNER results only: every "
             "unordered pair with >= 30 pseudo-unknown rows in both directions is ranked by the TM deficit = best "
             "tree J - best TM J (5% budget, mean of the two directions, any configuration / decision); pairs are "
             "taken greedily in that order, skipping a pair that shares a family with an already chosen new pair "
             "(overlap with the revision-1 pair allowed); UNSW-NB15 three new pairs, CICIDS2017 two (the only two "
             "possible: WebAttack has 16 pseudo-unknown rows).")
PAIRS = {"unsw": [("DoS", "Fuzzers"), ("Analysis", "DoS"), ("Backdoor", "Exploits"), ("Reconnaissance", "Shellcode")],
         "cic": [("DDoS", "PortScan"), ("BruteForce", "DDoS"), ("DoS", "PortScan")]}
SEED = 42
SEEDS3 = [7, 42, 99]
EPOCH_CKPTS = [1, 2, 5, 10, 20]
STOP_RULE = ("checkpoints evaluated in order; the epoch kept is the best checkpoint before two consecutive "
             "checkpoints fail to raise the selection-half J (5%, mean of the two directions) by more than 0.005 "
             "(ties: fewer epochs)")
S_PER_CLASS = 10000
TRACK_ARCHS = {"mc": ["single_mc"], "banks": r2.BANK_ARCHS, "opensatm": ["two_stage"]}
SMOKE = __import__("os").environ.get("R2_SMOKE") == "1"   # tiny end-to-end check of every stage
if SMOKE:
    AUD = AUD.parent / "r2_smoke"
    SEEDS3, EPOCH_CKPTS, S_PER_CLASS = [42, 7], [1, 2], 1000
    _n51 = dc.n51()
    _n51.BANK_GRID, _n51.MC_GRID = _n51.BANK_GRID[:1], _n51.MC_GRID[:1]
    _n51.RF_GRID, _n51.XGB_GRID = _n51.RF_GRID[:1], _n51.XGB_GRID[:1]
HP_S, HP_W, HP_C, HP_R = (2.0, 5.0, 10.0, 15.0), (False, True), (300, 1000, 3000), (0.05, 0.25)
if SMOKE:
    HP_S, HP_W, HP_C, HP_R = (5.0,), (False,), (100,), (0.05,)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pdir(ds, a, b):
    return AUD / ds / f"{a.lower()}__{b.lower()}"


class Pair:
    def __init__(self, ds, a, b):
        self.D = dc.Data(ds, pdir(ds, a, b))
        D = self.D
        self.cal = r2.split_cal(D.y_val)
        self.y_cal, self.y_rep = D.y_val[self.cal], D.y_val[~self.cal]
        self.rep_idx = np.flatnonzero(~self.cal)
        self.X = {"cal": D.X_val[self.cal], "rep": D.X_val[~self.cal]}
        for t in D.dirs:
            for h in ("sel", "rep"):
                self.X[("pu", t, h)] = D.X_pu[t][h]
        self.C = {"cal": None, "rep": None}
        Cv = np.load(D.dir / "C_val.npy")
        self.C = {"cal": Cv[self.cal], "rep": Cv[~self.cal]}
        for t in D.dirs:
            for h in ("sel", "rep"):
                self.C[("pu", t, h)] = D.C_pu[t][h]
        self.dirs = D.dirs
        self.ni, self.fams = D.ni, D.fams
        self.bank_classes = [D.ni] + list(D.fams)

    # ---------------- TM scoring ----------------
    def votes(self, kind, models):
        if kind == "banks":
            order = ["normal"] + [f"fam{c}" for c in self.fams]
            ms = [models[n] for n in order]
            f = lambda X: np.stack([dc.votes(m, X) for m in ms], 1)
            return {k: f(X) for k, X in self.X.items()}, ms
        return {k: dc.votes(models, X) for k, X in self.X.items()}, models

    def own_cal(self, kind):
        y = self.y_cal
        if kind == "banks":
            return [y == self.ni] + [y == c for c in self.fams]
        return [y == c for c in self.D.classes]

    def score(self, kind, models, mechs=None, archs=None):
        V, ms = self.votes(kind, models)
        T = (ms[0] if kind == "banks" else ms)["T"]
        ranges = r2.vote_ranges(kind, ms)
        mechs = mechs or (r2.MECHS_BANKS if kind == "banks" else r2.MECHS_MC)
        Sm, info = r2.transforms(kind, V, T, self.own_cal(kind), ranges, mechs)
        sat = {k: float((np.abs(v) > T).reshape(len(v), -1).any(1).mean()) if len(v) else 0.0 for k, v in V.items()}
        classes = self.bank_classes if kind == "banks" else self.D.classes
        rows = r2.evaluate(kind, Sm, self.y_cal, self.y_rep, self.dirs, self.ni, self.fams, classes, sat,
                           archs=archs)
        return rows, {"T": T, "ranges": ranges.tolist(), "transform": info, "sat": {str(k): v for k, v in sat.items()},
                      "V": V, "ms": ms}

    def quantify(self, kind, V, ms):
        """Tasks 3/4 on Phase 6's layout: whole known validation array (cal and
        rep in their original order), pseudo-unknown arrays per direction."""
        D = self.D
        Vval = np.empty((len(D.y_val),) + V["cal"].shape[1:], V["cal"].dtype)
        Vval[self.cal], Vval[~self.cal] = V["cal"], V["rep"]
        Vpu = [np.concatenate([V[("pu", t, "sel")], V[("pu", t, "rep")]]) for t in self.dirs]
        T = (ms[0] if kind == "banks" else ms)["T"]
        classes = self.bank_classes if kind == "banks" else D.classes
        return {"perturbation": r2.perturbation_effects(kind, Vval, Vpu, T, D.y_val, self.ni, self.fams, classes),
                "zcal_compare": r2.zcal_compare_rows(kind, Vval, Vpu, T, D.y_val, self.ni, self.fams, classes)}

    # ---------------- trees ----------------
    def tree_fit_eval(self, kind, rep, cfg, pos, seed, weighted):
        """Fit on cap positions `pos` (repeats allowed), score every array."""
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        D = self.D
        y = D.y_fit[D.cap][pos]
        if rep == "boolean":
            Xf = dc.load_rows(D.dir, "X_fit", D.cap[pos]).astype(np.float32)
            A = {k: v.astype(np.float32) for k, v in self.X.items()}
        else:
            Xf = np.asarray(np.load(D.dir / "C_cap.npy", mmap_mode="r")[pos])
            A = self.C
        classes = sorted(np.unique(y).tolist())
        enc = {c: i for i, c in enumerate(classes)}
        ye = np.array([enc[c] for c in y])
        t0 = time.perf_counter()
        if kind == "rf":
            p = dict(cfg)
            if not weighted:
                p["class_weight"] = None
            m = RandomForestClassifier(random_state=seed, n_jobs=8, **p).fit(Xf, ye)
            size = dc.n51().packed_bytes(dc.n51().rf_compact(m))
        else:
            w = len(ye) / (len(classes) * np.bincount(ye)) if weighted else np.ones(len(classes))
            m = XGBClassifier(random_state=seed, n_jobs=8, tree_method="hist", eval_metric="mlogloss",
                              **cfg).fit(Xf, ye, sample_weight=w[ye])
            size = dc.n51().packed_bytes(dc.n51().xgb_compact(m))
        fit_s = time.perf_counter() - t0
        P = {k: m.predict_proba(v) for k, v in A.items()}
        rows = r2.tree_rows(P, classes, self.y_cal, self.y_rep, self.dirs, self.ni, self.fams)
        return rows, size, fit_s


# ======================= stages =======================

def stage_grid(ds, Pp):
    D = Pp.D
    jobs, info = [], {}
    for st in ("smote", "none"):
        for ci, cfg in enumerate(dc.n51().BANK_GRID):
            cfg = {k: v for k, v in cfg.items() if k != "epochs"}
            j, inf = dc.bank_jobs(D, ("bank", st, ci), cfg, SEED, [1], st=st)
            jobs += j
            info[f"bank|{st}|{ci}"] = inf
        for ci, cfg in enumerate(dc.n51().MC_GRID):
            cfg = {k: v for k, v in cfg.items() if k != "epochs"}
            src, idx = dc.phase6_mc_idx(D, st, SEED)
            jobs += dc.mc_jobs(D, ("mc", st, ci), cfg, SEED, [1], idx, source=src)
    log(f"grid: {len(jobs)} models")
    res = dc.train(jobs)
    log("trained")
    out = {"configs": [], "sample_info": info, "trees": []}
    for st in ("smote", "none"):
        for kind, grid in (("banks", dc.n51().BANK_GRID), ("mc", dc.n51().MC_GRID)):
            for ci, cfg in enumerate(grid):
                cfg = {k: v for k, v in cfg.items() if k != "epochs"}
                tag = ("bank" if kind == "banks" else "mc", st, ci)
                if kind == "banks":
                    ms = {k[1]: v["models"][1] for k, v in res.items() if k[0] == tag}
                    t = sum(v["time"][1] for k, v in res.items() if k[0] == tag)
                else:
                    ms = res[(tag, "mc")]["models"][1]
                    t = res[(tag, "mc")]["time"][1]
                rows, sc = Pp.score(kind, ms)
                q = Pp.quantify(kind, sc["V"], sc["ms"])
                size = dc.n51().packed_bytes(dc.n51().tm_compact(sc["ms"] if kind == "banks" else [sc["ms"]]))
                entry = {"track": kind, "st": st, "ci": ci, "cfg": cfg, "train_s": t, "size_compact": size,
                         "rows": r2.compact(rows), "quantify": q, "transform": sc["transform"], "sat": sc["sat"]}
                if kind == "banks":
                    entry["bank_scale"] = r2.bank_scale_stats(sc["V"]["cal"], sc["T"], Pp.y_cal, Pp.ni, Pp.fams,
                                                              np.array(sc["ranges"]))
                out["configs"].append(entry)
                log(f"  {kind} {st} {cfg}: scored")
    # Phase 6 trees: capped real rows, balanced class weights (model-specific)
    m = dc.n51()
    pos_all = np.arange(len(D.cap))
    for rep in ("boolean", "continuous"):
        for kind, grid in (("rf", m.RF_GRID), ("xgb", m.XGB_GRID)):
            for cfg in grid:
                rows, size, fit_s = Pp.tree_fit_eval(kind, rep, cfg, pos_all, SEED, weighted=True)
                out["trees"].append({"model": kind, "repr": rep, "cfg": cfg, "size_compact": size, "fit_s": fit_s,
                                     "rows": r2.compact(rows)})
        log(f"  trees {rep}: done")
    out["selected"] = select_grid(out)
    for k, v in out["selected"].items():
        log(f"  selected {k}: J_sel {v['J_sel']:.3f} {v.get('st', '')} {v['cfg']} {v['decision']}")
    return out


def _rows_sel(rows):
    """compact rows (direction-averaged) -> rows usable by r2.best / J_sel."""
    return [dict(r, dir="avg") for r in rows]


def select_grid(out):
    sel = {}
    for track in ("mc", "banks", "opensatm"):
        best = None
        for c in out["configs"]:
            if c["track"] != ("mc" if track == "mc" else "banks"):
                continue
            J, dec = r2.best(_rows_sel(c["rows"]), archs=TRACK_ARCHS[track])
            if dec is not None and (best is None or J > best[0] + 1e-12):
                best = (J, c, dec)
        J, c, dec = best
        sel[track] = {"J_sel": J, "st": c["st"], "ci": c["ci"], "cfg": c["cfg"], "decision": list(dec)}
    for model in ("rf", "xgb"):
        for rep in ("boolean", "continuous"):
            best = None
            for t in out["trees"]:
                if t["model"] != model or t["repr"] != rep:
                    continue
                J, dec = r2.best(_rows_sel(t["rows"]))
                if dec is not None and (best is None or J > best[0] + 1e-12):
                    best = (J, t, dec)
            J, t, dec = best
            sel[f"{model}_{rep}"] = {"J_sel": J, "cfg": t["cfg"], "decision": list(dec)}
    return sel


def early_stop(curve, eps=0.005):
    best_ep, best_J, fails = curve[0][0], curve[0][1], 0
    for ep, J in curve[1:]:
        if J > best_J + eps:
            best_ep, best_J, fails = ep, J, 0
        else:
            fails += 1
            if fails == 2:
                break
    return best_ep


def stage_epochs(ds, Pp):
    D = Pp.D
    g = json.load(open(D.dir / "grid.json"))["selected"]
    uniq = {}
    for track in ("mc", "banks", "opensatm"):
        s = g[track]
        kind = "mc" if track == "mc" else "banks"
        uniq.setdefault((kind, s["st"], json.dumps(s["cfg"], sort_keys=True)), []).append(track)
    jobs = []
    for (kind, st, cfgs) in uniq:
        cfg = json.loads(cfgs)
        tag = (kind, st, cfgs)
        if kind == "banks":
            jobs += dc.bank_jobs(D, tag, cfg, SEED, EPOCH_CKPTS, st=st)[0]
        else:
            src, idx = dc.phase6_mc_idx(D, st, SEED)
            jobs += dc.mc_jobs(D, tag, cfg, SEED, EPOCH_CKPTS, idx, source=src)
    log(f"epochs: {len(jobs)} models x {EPOCH_CKPTS}")
    res = dc.train(jobs)
    out = {"checkpoints": EPOCH_CKPTS, "stop_rule": STOP_RULE, "tracks": {}}
    for (kind, st, cfgs), tracks in uniq.items():
        tag = (kind, st, cfgs)
        per = []
        for ep in EPOCH_CKPTS:
            if kind == "banks":
                ms = {k[1]: v["models"][ep] for k, v in res.items() if k[0] == tag}
                t = sum(v["time"][ep] for k, v in res.items() if k[0] == tag)
            else:
                ms = res[(tag, "mc")]["models"][ep]
                t = res[(tag, "mc")]["time"][ep]
            rows, sc = Pp.score(kind, ms)
            per.append({"epoch": ep, "train_s": t, "rows": rows, "clauses": dc.clause_stats(ms),
                        "sat_known": sc["sat"].get("rep")})
            log(f"  {kind} {st} {cfgs} epoch {ep} scored")
        for track in tracks:
            dec = tuple(g[track]["decision"])
            curve = [(p["epoch"], r2.J_sel(p["rows"], dec)) for p in per]
            E = early_stop(curve)
            redec = [(p["epoch"],) + r2.best(p["rows"], archs=TRACK_ARCHS[track]) for p in per]
            out["tracks"][track] = {
                "kind": kind, "st": st, "cfg": json.loads(cfgs), "decision": list(dec), "curve_J_sel": curve,
                "best_epoch": E, "curve_best_decision": [(e, J, list(d) if d else None) for e, J, d in redec],
                "per_epoch": [{"epoch": p["epoch"], "train_s": p["train_s"], "clauses": p["clauses"],
                               "sat_known": p["sat_known"], "report": r2.summary(p["rows"], dec),
                               "select": r2.summary(p["rows"], dec, half="sel")} for p in per]}
            log(f"  {track}: J_sel by epoch {[(e, round(j, 3)) for e, j in curve]} -> {E}")
    return out


def stage_hp(ds, Pp):
    D = Pp.D
    g = json.load(open(D.dir / "grid.json"))["selected"]
    ep = json.load(open(D.dir / "epochs.json"))["tracks"]
    out = {"tracks": {}}
    for track in ("mc", "banks"):
        kind = track
        st = g[track]["st"]
        E = ep[track]["best_epoch"]
        ck = sorted({1, 2, E, min(2 * E, 20)})
        archs = TRACK_ARCHS[track]
        base = dict(g[track]["cfg"])
        steps = []

        def run(cfgs, label):
            jobs, tags = [], []
            for cfg in cfgs:
                tag = ("hp", track, json.dumps(cfg, sort_keys=True))
                if kind == "banks":
                    jobs += dc.bank_jobs(D, tag, cfg, SEED, ck, st=st)[0]
                else:
                    src, idx = dc.phase6_mc_idx(D, st, SEED)
                    jobs += dc.mc_jobs(D, tag, cfg, SEED, ck, idx, source=src)
                tags.append((cfg, tag))
            res = dc.train(jobs)
            rs = []
            for cfg, tag in tags:
                per = []
                for e in ck:
                    if kind == "banks":
                        ms = {k[1]: v["models"][e] for k, v in res.items() if k[0] == tag}
                        t = sum(v["time"][e] for k, v in res.items() if k[0] == tag)
                    else:
                        ms = res[(tag, "mc")]["models"][e]
                        t = res[(tag, "mc")]["time"][e]
                    rows, _ = Pp.score(kind, ms)
                    J, dec = r2.best(rows, archs=archs)
                    per.append({"epoch": e, "J_sel": J, "decision": list(dec) if dec else None, "train_s": t,
                                "clauses": dc.clause_stats(ms)})
                curve = [(p["epoch"], p["J_sel"]) for p in per]
                Eb = early_stop(curve)
                b = next(p for p in per if p["epoch"] == Eb)
                rs.append({"cfg": cfg, "best_epoch": Eb, "J_sel": b["J_sel"], "decision": b["decision"],
                           "train_s": b["train_s"], "clauses": b["clauses"], "curve": curve})
                log(f"  {track} {label} {cfg}: ep {Eb} J_sel {b['J_sel']:.3f} {b['decision']}")
            steps.append({"step": label, "results": rs})
            return max(rs, key=lambda r: r["J_sel"])

        best = run([{**base, "s": s} for s in HP_S], "specificity")
        best = run([{**best["cfg"], "weighted": w} for w in HP_W], "weighted")
        best = run([{**best["cfg"], "clauses": c, "T": max(1, int(round(c * r)))} for c in HP_C
                    for r in HP_R], "clauses_T")
        out["tracks"][track] = {"st": st, "checkpoints": ck, "steps": steps, "selected": best}
        log(f"  {track}: selected {best['cfg']} epoch {best['best_epoch']} {best['decision']}")
    return out


def balanced_sample(D, seed=SEED, per_class=S_PER_CLASS):
    """The controlled training sample: per class at most `per_class` distinct
    capped real rows (without replacement), then random oversampling with
    replacement to exactly `per_class` rows per class. Positions into D.cap."""
    rng = np.random.default_rng(seed)
    yc = D.y_fit[D.cap]
    pos, distinct = [], []
    for c in D.classes:
        i = np.flatnonzero(yc == c)
        d = rng.choice(i, per_class, replace=False) if len(i) > per_class else i
        distinct.append(d)
        extra = rng.choice(d, per_class - len(d), replace=True) if len(d) < per_class else np.array([], int)
        pos.append(np.concatenate([d, extra]))
    return np.concatenate(pos), np.concatenate(distinct)


def stage_final(ds, Pp):
    D = Pp.D
    g = json.load(open(D.dir / "grid.json"))["selected"]
    hp = json.load(open(D.dir / "hp.json"))["tracks"]
    pos, distinct = balanced_sample(D)
    np.save(D.dir / "S_bal_cap_pos.npy", pos)
    np.save(D.dir / "S_bal_fit_idx.npy", D.cap[pos])
    yS = D.y_fit[D.cap][pos]
    out = {"S": {"per_class": S_PER_CLASS, "n_rows": int(len(pos)), "n_distinct": int(len(np.unique(pos))),
                 "rows_per_class": {int(c): int((yS == c).sum()) for c in D.classes},
                 "distinct_per_class": {int(c): int((D.y_fit[D.cap][distinct] == c).sum()) for c in D.classes},
                 "files": ["S_bal_cap_pos.npy", "S_bal_fit_idx.npy"]},
           "systems": {}, "hp": {t: hp[t]["selected"] for t in hp}}
    cfg_mc = {k: v for k, v in hp["mc"]["selected"]["cfg"].items()}
    cfg_b = {k: v for k, v in hp["banks"]["selected"]["cfg"].items()}
    E_mc, E_b = hp["mc"]["selected"]["best_epoch"], hp["banks"]["selected"]["best_epoch"]
    jobs = []
    for seed in SEEDS3:
        # matched: TM multi-class and TM banks (one-vs-rest) on S
        jobs += [j + (Pp.rep_idx,) for j in dc.mc_jobs(D, ("m_mc", seed), cfg_mc, seed, [E_mc], D.cap[pos],
                                                        source="fit")]
        jobs += dc.bank_jobs(D, ("m_banks", seed), cfg_b, seed, [E_b], max_pos=None, neg_mode="all",
                             base=("fit", D.cap[pos], yS))[0]
        # model-specific: the same configurations on Phase 6's samples
        src, idx = dc.phase6_mc_idx(D, hp["mc"]["st"], seed)
        jobs += [j + (Pp.rep_idx,) for j in dc.mc_jobs(D, ("p_mc", seed), cfg_mc, seed, [E_mc], idx, source=src)]
        jobs += dc.bank_jobs(D, ("p_banks", seed), cfg_b, seed, [E_b], st=hp["banks"]["st"])[0]
    log(f"final: {len(jobs)} TM models")
    res = dc.train(jobs)
    log("trained")
    tm_rows = {}
    for seed in SEEDS3:
        for tag, kind, E in ((("m_mc", seed), "mc", E_mc), (("m_banks", seed), "banks", E_b),
                             (("p_mc", seed), "mc", E_mc), (("p_banks", seed), "banks", E_b)):
            if kind == "banks":
                ms = {k[1]: v["models"][E] for k, v in res.items() if k[0] == tag}
                t = sum(v["time"][E] for k, v in res.items() if k[0] == tag)
                n_rows = sum(v["n_rows"] for k, v in res.items() if k[0] == tag)
            else:
                rr = res[(tag, "mc")]
                ms, t, n_rows = rr["models"][E], rr["time"][E], rr["n_rows"]
            rows, sc = Pp.score(kind, ms)
            size = dc.n51().packed_bytes(dc.n51().tm_compact(sc["ms"] if kind == "banks" else [sc["ms"]]))
            e = {"rows": rows, "train_s": t, "size_compact": size, "n_rows": n_rows,
                 "sat_rep": sc["sat"].get("rep"), "sat_pu_rep": float(np.mean([sc["sat"][str(("pu", d, "rep"))]
                                                                                for d in Pp.dirs]))}
            if kind == "mc":                                  # native tmu closed-set reference (rep half)
                rr = res[(tag, "mc")]
                cl = np.asarray(D.classes)
                nat = cl[np.asarray(rr["native_pred"]).astype(int)]
                cust = cl[np.clip(sc["V"]["rep"], -sc["T"], sc["T"]).argmax(1)]
                from sklearn.metrics import precision_recall_fscore_support as prf
                e["native"] = {"closed_f1": float(prf(Pp.y_rep, nat, labels=D.classes, average="macro",
                                                      zero_division=0)[2]),
                               "katk_f1_closed": float(prf(Pp.y_rep, nat, labels=Pp.fams, average="macro",
                                                           zero_division=0)[2]),
                               "agreement_with_custom_argmax": float((nat == cust).mean()),
                               "predict_s": rr["native_pred_s"], "n": int(len(nat))}
            tm_rows[tag] = e
            log(f"  {tag} scored")
    # trees: matched (S, no class weights) and model-specific (capped rows, balanced weights)
    m = dc.n51()
    tree_res = {}
    for variant, tpos, weighted in (("m", pos, False), ("p", np.arange(len(D.cap)), True)):
        for rep in ("boolean", "continuous"):
            for kind, grid in (("rf", m.RF_GRID), ("xgb", m.XGB_GRID)):
                if variant == "p":                            # model-specific: the grid stage's seed-42 choice
                    gs = g[f"{kind}_{rep}"]
                    rows, size, fit_s = Pp.tree_fit_eval(kind, rep, gs["cfg"], tpos, SEED, weighted)
                    best = (gs["J_sel"], gs["cfg"], tuple(gs["decision"]), rows, size, fit_s)
                else:
                    best = None
                    for cfg in grid:                          # configuration chosen with seed 42
                        rows, size, fit_s = Pp.tree_fit_eval(kind, rep, cfg, tpos, SEED, weighted)
                        J, dec = r2.best(rows)
                        if best is None or J > best[0] + 1e-12:
                            best = (J, cfg, dec, rows, size, fit_s)
                J, cfg, dec, rows, size, fit_s = best
                seeds = {SEED: {"rows": rows, "size_compact": size, "train_s": fit_s}}
                for seed in SEEDS3:
                    if seed != SEED:
                        rws, sz, fs = Pp.tree_fit_eval(kind, rep, cfg, tpos, seed, weighted)
                        seeds[seed] = {"rows": rws, "size_compact": sz, "train_s": fs}
                tree_res[(variant, kind, rep)] = {"cfg": cfg, "decision": list(dec), "J_sel": J, "seeds": seeds}
                log(f"  trees {variant} {kind} {rep}: {cfg} {dec} J_sel {J:.3f}")
    # per system: decision chosen on seed 42's selection half, reported on rep for every seed
    enc_b, enc_c = D.meta["enc_bool_bytes"], None
    systems = {}
    for variant in ("m", "p"):
        specs = [("TM_mc_single", f"{variant}_mc", ["single_mc"]),
                 ("TM_banks_single", f"{variant}_banks", ["single_banks"]),
                 ("OpenSATM_two_stage", f"{variant}_banks", ["two_stage"]),
                 ("TM_banks_best_mechanism", f"{variant}_banks", r2.BANK_ARCHS)]
        for name, tg, archs in specs:
            J, dec = r2.best(tm_rows[(tg, SEED)]["rows"], archs=archs)
            per_seed = {}
            for seed in SEEDS3:
                e = tm_rows[(tg, seed)]
                per_seed[seed] = {"report": r2.seed_report(e["rows"], dec, archs), "train_s": e["train_s"],
                                  "size_compact": e["size_compact"], "sat_known": e["sat_rep"],
                                  "sat_pu": e["sat_pu_rep"], "n_rows": e["n_rows"]}
                if "native" in e:
                    per_seed[seed]["native"] = e["native"]
            systems[f"{variant}|{name}"] = {"decision": list(dec) if dec else None, "J_sel": J,
                                            "per_seed": per_seed, "agg": aggregate(per_seed)}
        for kind in ("rf", "xgb"):
            for rep in ("boolean", "continuous"):
                tr = tree_res[(variant, kind, rep)]
                per_seed = {s: {"report": r2.seed_report(v["rows"], tr["decision"]), "train_s": v["train_s"],
                                "size_compact": v["size_compact"]} for s, v in tr["seeds"].items()}
                systems[f"{variant}|{kind.upper()}_{rep}"] = {"decision": tr["decision"], "cfg": tr["cfg"],
                                                              "J_sel": tr["J_sel"], "per_seed": per_seed,
                                                              "agg": aggregate(per_seed)}
    out["systems"] = systems
    # revision 3: every decision's direction-averaged rows per model and seed, so that aggregates and
    # fallbacks can be recomputed without retraining
    out["rows_compact"] = {f"{tg}|{seed}": r2.compact(e["rows"]) for (tg, seed), e in tm_rows.items()}
    out["rows_compact"].update({f"{v}|{k}_{rp}|{s}": r2.compact(x["rows"])
                                for (v, k, rp), tr in tree_res.items() for s, x in tr["seeds"].items()})
    out["encoder_bytes_boolean"] = enc_b
    # Task 9 on the matched seed-42 banks and mc: every decision mechanism, best mech/rule each
    out["mechanisms"] = mechanism_table(tm_rows[(("m_banks", SEED))]["rows"], tm_rows[(("m_mc", SEED))]["rows"])
    out["mechanisms_model_specific"] = mechanism_table(tm_rows[(("p_banks", SEED))]["rows"],
                                                       tm_rows[(("p_mc", SEED))]["rows"])
    return out


def mechanism_table(bank_rows, mc_rows):
    out = {}
    for arch in r2.BANK_ARCHS:
        J, dec = r2.best(bank_rows, archs=[arch])
        out[arch] = {"decision": list(dec) if dec else None, "J_sel": J,
                     "report": r2.summary(bank_rows, dec) if dec else None}
    J, dec = r2.best(mc_rows, archs=["single_mc"])
    out["single_mc"] = {"decision": list(dec) if dec else None, "J_sel": J,
                        "report": r2.summary(mc_rows, dec) if dec else None}
    return out


def aggregate(per_seed):
    """Across seeds, per budget. Revision 3 (Task 1): no run is dropped
    silently. Every seed has a status: 'primary' (selected decision feasible),
    'fallback' (infeasible; replaced by the best feasible decision on that
    seed's own selection half, see diag_r2.seed_report) or 'failed'.
      mean/sd over all seeds that have a result (primary + fallback);
      complete = no seed failed;
      'primary_only' = mean/sd over the primary seeds alone, with their count.
    np.mean/np.std (not nan-) are used, so an undefined metric stays
    undefined instead of being averaged over fewer seeds."""
    agg = {}
    for b in ("0.01", "0.05", "0.10"):
        st = {s: (v["report"].get(b) or {"feasible": False, "status": "failed"}) for s, v in per_seed.items()}
        status = {s: r.get("status", "primary" if r.get("feasible") else "failed") for s, r in st.items()}
        used = [r for s, r in st.items() if status[s] in ("primary", "fallback")]
        prim = [r for s, r in st.items() if status[s] == "primary"]

        def ms(R):
            return {k: [float(np.mean([r[k] for r in R])), float(np.std([r[k] for r in R]))]
                    for k in r2.KEYS if R and all(k in r for r in R)}
        a = ms(used)
        a["n_seeds"] = len(st)
        a["n_primary"] = sum(x == "primary" for x in status.values())
        a["n_fallback"] = sum(x == "fallback" for x in status.values())
        a["n_failed"] = sum(x == "failed" for x in status.values())
        a["complete"] = a["n_failed"] == 0
        a["status_by_seed"] = {str(s): x for s, x in status.items()}
        a["fallback_decisions"] = {str(s): r.get("fallback_decision") for s, r in st.items()
                                   if status[s] == "fallback"}
        a["primary_only"] = {**ms(prim), "n": len(prim)}
        agg[b] = a
    agg["train_s"] = float(np.mean([v["train_s"] for v in per_seed.values()]))
    agg["size_compact"] = float(np.mean([v["size_compact"] for v in per_seed.values()]))
    nat = [v["native"] for v in per_seed.values() if "native" in v]
    if nat:
        agg["native"] = {k: [float(np.mean([n[k] for n in nat])), float(np.std([n[k] for n in nat]))]
                         for k in ("closed_f1", "katk_f1_closed", "agreement_with_custom_argmax")}
    return agg


def strip(o):
    """Drop raw per-row lists from the final stage (kept: summaries)."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("rows", "V", "ms")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def main():
    ds, a, b, stage = sys.argv[1:5]
    d = pdir(ds, a, b)
    if stage == "prep":
        d.mkdir(parents=True, exist_ok=True)
        meta = dc.prep(ds, (a, b), d)
        log(json.dumps({k: v for k, v in meta.items() if k != "names"}))
        return
    Pp = Pair(ds, a, b)
    t0 = time.perf_counter()
    out = {"grid": stage_grid, "epochs": stage_epochs, "hp": stage_hp, "final": stage_final}[stage](ds, Pp)
    out["elapsed_s"] = time.perf_counter() - t0
    out["pair"], out["pair_rule"] = [a, b], PAIR_RULE
    json.dump(strip(out) if stage == "final" else out, open(d / f"{stage}.json", "w"),
              default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    log(f"wrote {d / (stage + '.json')} in {out['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
