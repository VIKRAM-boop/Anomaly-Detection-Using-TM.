"""
Phase 7: outer refit and single evaluation on the outer test data.

For every outer family u, system and size budget, 91_p7_select.py chose a
candidate (model configuration, training sample, epoch, score mechanism,
architecture, rule) and a fixed fallback order from INNER results only. This
script trains it on u's outer fit data with seeds 7, 42, 99, 1234, 2024,
calibrates the rejection thresholds on u's known outer validation rows at
1/5/10%, and evaluates it once on u's outer test rows (known families + u).

Corrected implementation throughout (asserted): openset_core decisions (no
score perturbation, deterministic ties, strict floor budgets, infeasibility
reported), corrected zcal, validation-selected mechanism and epoch, gate
threshold by gate_threshold, configured epochs and weighting.

Strict size budgets: the actual outer pipeline (encoder + compact model +
rejection state) is sized for every seed; if the largest exceeds the budget
the candidate is discarded unevaluated and the next one in the fallback order
is trained (sizes are the only information used).

Infeasible calibrations (Task 1): if the selected decision is infeasible on
the outer validation rows for a seed and budget, the seed is not dropped. The
next candidate in the inner fallback order that uses the SAME trained model
and is feasible on the outer validation rows is used instead (status
'fallback', recorded); if none is, the seed is 'failed' and has no metrics.
Only inner rankings and outer validation rows decide; no test row is used.
Size of a fallback (review item 11): the pipeline size is recorded per seed
AND rejection budget with the decision actually used (size_pipeline_used),
and a fallback whose rejection state would exceed the size budget is skipped.
(Results produced before this change recorded the primary's rejection state;
98_p7_size_check.py recomputes them: all fallbacks were smaller, none broke
a budget.)

Order of operations: TMScored computes outer-test votes when a model is
loaded, before the size check of the next candidate. Those votes are not read
by any selection step: the size check uses serialised sizes only, and the
feasibility of a decision is decided on the outer validation rows (calib)
before pred() touches the test scores.

Variants
  p  model-specific: each system with the training sample its own inner
     search selected (Phase 6 recipe: TM smote/none sample, banks <= 10,000
     positives, mc <= 10,000 rows per class; trees on the capped real rows
     with balanced class weights). Every size budget.
  m  matched (unrestricted budget only): every system's unrestricted pick
     retrained on ONE balanced sample S_bal of u's capped outer fit rows
     (<= 10,000 distinct rows per class, oversampled to exactly 10,000; same
     rows and multiplicities for every model; Boolean features for the TM
     and *_boolean trees, the same rows' continuous features for
     *_continuous); no class weights; indices saved (S_bal_pos.npy).

Metrics per seed and budget: closed-set macro F1 (known test rows, no
rejection), known-attack macro F1, unknown recall / precision / F1, AUROC,
AUPRC, known rejection on calibration (outer validation) and on test known
rows, Normal false-alarm rate, unknowns sent to Normal, score saturation
(test), threshold ties at calibration, class ties, serialised size, training
time, inference latency (scoring + decision, per row). Multi-class TM: tmu's
native predict() on the outer test rows as the closed-set reference.

Writes ~/tm_scratch/p7/<ds>/outer/<u>.json
Usage: 92_p7_outer.py <unsw|cic> [family ...]
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


DS = sys.argv[1]
s55 = _load("s55", "55_outer_refit.py")          # outer data, encoders (reads sys.argv[1])
s54 = _load("s54", "54_nested_select.py")
import diag_common as dc  # noqa: E402
import diag_r2 as r2  # noqa: E402

core = dc.n51().core
assert not core.LEGACY, "TM_LEGACY_DECISIONS must not be set for Phase 7"
P7 = Path(os.environ.get("P7_ROOT", Path.home() / "tm_scratch" / "p7"))
SMOKE = os.environ.get("P7_SMOKE") == "1"
SEEDS = [7, 42, 99, 1234, 2024]
if SMOKE:
    P7 = P7.parent / "p7_smoke"
    SEEDS = [7, 42]
UNK = r2.UNK
BUDGETS = r2.BUDGETS
S_PER_CLASS = 10000
SYSTEMS = ["TM_mc_single", "TM_banks_single", "OpenSATM_two_stage", "RF_boolean", "XGB_boolean", "RF_continuous",
           "XGB_continuous"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------- outer fold on disk, in diag_common's pair format ----------------

def prep_outer(u):
    d = P7 / DS / "outer" / u.lower()
    if (d / "meta.json").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    src_s = s55.DATA / f"openset_medium_{u.lower()}"
    src_n = s55.DATA / f"openset_medium_{u.lower()}_none"
    yf = np.load(src_n / "y_fit.npy").astype(np.int64)
    dc.save_packed(d / "X_fit", np.load(src_n / "X_fit.npy"))
    np.save(d / "y_fit.npy", yf)
    dc.save_packed(d / "X_smote", np.load(src_s / "X_fit.npy"))
    np.save(d / "y_smote.npy", np.load(src_s / "y_fit.npy").astype(np.int64))
    for f in ("X_val", "X_test"):
        a = np.load(src_n / f"{f}.npy", mmap_mode="r")
        assert np.array_equal(a[:1000], np.load(src_s / f"{f}.npy", mmap_mode="r")[:1000])
        os.symlink(src_n / f"{f}.npy", d / f"{f}.npy")
    for f in ("y_val", "y_test"):
        np.save(d / f"{f}.npy", np.load(src_n / f"{f}.npy").astype(np.int64))
    np.save(d / "cap_idx.npy", np.arange(len(yf)))       # the "none" fit set is the capped real rows
    Cf, yc, Cv, yv, Ct, yt = s55.tree_data(u, "continuous")
    assert np.array_equal(yc, yf) and np.array_equal(yv, np.load(d / "y_val.npy"))
    np.save(d / "C_cap.npy", np.asarray(Cf, np.float32))
    np.save(d / "C_val.npy", np.asarray(Cv, np.float32))
    np.save(d / "C_test.npy", np.asarray(Ct, np.float32))
    names = json.load(open(src_s / "meta.json"))["all_class_names"]
    ni = names.index("Normal")
    fams = sorted(set(np.unique(yf).tolist()) - {ni})
    enc = s55.encoder_info(u)
    json.dump({"ds": DS, "outer": u, "names": names, "ni": ni, "fams": fams, "dirs": [], "n_pu": {},
               "n_fit": int(len(yf)), "n_cap": int(len(yf)), "enc_bool_bytes": enc["enc_bool"],
               "enc_cont_bytes": enc["enc_cont"], "encoder_verified": enc}, open(d / "meta.json", "w"), indent=1)
    return d


class Fold:
    def __init__(self, u):
        self.u = u
        self.dir = prep_outer(u)
        self.D = dc.Data(DS, self.dir)
        D = self.D
        self.meta = D.meta
        self.ni, self.fams, self.classes = D.ni, D.fams, D.classes
        self.y_val = D.y_val
        self.X_test = np.load(self.dir / "X_test.npy")
        self.y_test = np.load(self.dir / "y_test.npy")
        self.kt, self.ut = self.y_test != UNK, self.y_test == UNK
        self.n_cls = len(self.classes)

    def s_bal(self):
        p = self.dir / "S_bal_pos.npy"
        if p.exists():
            return np.load(p)
        rng = np.random.default_rng(0)
        yc = self.D.y_fit[self.D.cap]
        pos = []
        for c in self.classes:
            i = np.flatnonzero(yc == c)
            dd = rng.choice(i, S_PER_CLASS, replace=False) if len(i) > S_PER_CLASS else i
            extra = rng.choice(dd, S_PER_CLASS - len(dd), replace=True) if len(dd) < S_PER_CLASS else np.array([], int)
            pos.append(np.concatenate([dd, extra]))
        pos = np.concatenate(pos)
        np.save(p, pos)
        return pos


# ---------------- TM ----------------

def tm_mkey(c):
    return json.dumps([c["track"], c["st"], c["cfg"], c.get("epoch", 1)], sort_keys=True)


def tm_jobs(F, c, seed, variant):
    D = F.D
    kind, st, cfg, ep = c["track"], c["st"], dict(c["cfg"]), int(c.get("epoch", 1))
    tag = (variant, tm_mkey(c), seed)
    if variant == "m":
        pos = F.s_bal()
        yS = D.y_fit[D.cap][pos]
        if kind == "banks":
            return dc.bank_jobs(D, tag, cfg, seed, [ep], max_pos=None, neg_mode="all", base=("fit", D.cap[pos], yS))[0]
        return [j + (np.arange(len(F.y_test)), "X_test.npy") for j in dc.mc_jobs(D, tag, cfg, seed, [ep], D.cap[pos])]
    if kind == "banks":
        return dc.bank_jobs(D, tag, cfg, seed, [ep], st=st)[0]
    src, idx = dc.phase6_mc_idx(D, st, seed)
    return [j + (np.arange(len(F.y_test)), "X_test.npy") for j in dc.mc_jobs(D, tag, cfg, seed, [ep], idx, source=src)]


def collect_tm(res, tag, kind, ep):
    if kind == "banks":
        ms = {k[1]: v["models"][ep] for k, v in res.items() if k[0] == tag}
        return ms, sum(v["time"][ep] for k, v in res.items() if k[0] == tag), None
    r = res[(tag, "mc")]
    return r["models"][ep], r["time"][ep], r


class TMScored:
    """Votes of one trained model (bank set or multi-class) on validation and test."""

    def __init__(self, F, kind, models, train_s, native=None):
        self.F, self.kind = F, kind
        if kind == "banks":
            order = ["normal"] + [f"fam{c}" for c in F.fams]
            self.ms = [models[n] for n in order]
            t0 = time.perf_counter()
            Vt = np.stack([dc.votes(m, F.X_test) for m in self.ms], 1)
            self.score_s = time.perf_counter() - t0
            Vv = np.stack([dc.votes(m, F.D.X_val) for m in self.ms], 1)
            self.T = self.ms[0]["T"]
            self.classes = [F.ni] + list(F.fams)
            self.own = [F.y_val == F.ni] + [F.y_val == c for c in F.fams]
            self.size = dc.n51().packed_bytes(dc.n51().tm_compact(self.ms))
        else:
            self.ms = models
            t0 = time.perf_counter()
            Vt = dc.votes(models, F.X_test)
            self.score_s = time.perf_counter() - t0
            Vv = dc.votes(models, F.D.X_val)
            self.T = models["T"]
            self.classes = F.classes
            self.own = [F.y_val == c for c in F.classes]
            self.size = dc.n51().packed_bytes(dc.n51().tm_compact([models]))
        self.V = {"cal": Vv, "test": Vt}
        self.ranges = r2.vote_ranges(kind, self.ms)
        self.train_s = train_s
        self.sat = {"val": float((np.abs(Vv) > self.T).reshape(len(Vv), -1).any(1).mean()),
                    "test_known": float((np.abs(Vt[F.kt]) > self.T).reshape(int(F.kt.sum()), -1).any(1).mean()),
                    "test_unknown": float((np.abs(Vt[F.ut]) > self.T).reshape(int(F.ut.sum()), -1).any(1).mean())}
        self.native = None
        if native is not None and "native_pred" in native:
            cl = np.asarray(F.classes)
            nat = cl[np.asarray(native["native_pred"]).astype(int)]
            cust = cl[np.clip(Vt, -self.T, self.T).argmax(1)]
            from sklearn.metrics import precision_recall_fscore_support as prf
            self.native = {"closed_f1": float(prf(F.y_test[F.kt], nat[F.kt], labels=F.classes, average="macro",
                                                  zero_division=0)[2]),
                           "agreement_with_custom_argmax": float((nat == cust).mean()),
                           "predict_s_per_row": native["native_pred_s"] / len(nat), "n": int(len(nat))}
        self._S = {}

    def scores(self, mech):
        if mech not in self._S:
            self._S[mech] = r2.transforms(self.kind, self.V, self.T, self.own, self.ranges, [mech])[0][mech]
        return self._S[mech]


def evaluate_decision(F, S, kind, classes, dec, b, cal_only=False):
    """dec = (mech, arch, rule) on scores S={"cal","test"} -> (feasible, metrics, thr)."""
    mech, arch, rule = dec
    calib, pred, closed = r2.deciders(arch, rule, S["cal"], F.y_val, F.ni, F.fams, classes)
    thr = calib(b)
    if not thr.get("feasible", True):
        return False, None, r2_jsonable(thr)
    if cal_only:
        return True, None, r2_jsonable(thr)
    t0 = time.perf_counter()
    tp, tn = pred(S["test"], thr)
    dec_s = time.perf_counter() - t0
    vp, _ = pred(S["cal"], thr)
    cp = closed(S["test"])
    fc = r2.fam_cols(kind, S["test"], F.ni, classes) if kind != "tree" else None
    m = r2.metrics(tp[F.kt], tn[F.kt], tp[F.ut], tn[F.ut], F.y_test[F.kt], F.ni, F.fams, cp[F.kt],
                   fc[F.kt] if fc is not None else None)
    m["known_rej_cal"] = float((vp == UNK).mean())
    m["known_rej_test"] = m["known_rej"]
    m["thr_tied_cal"], m["thr_kmax"], m["thr_rejected_cal"] = thr.get("n_tied"), thr.get("kmax"), thr.get("n_rejected")
    tie_src = S["test"] if arch in ("single_mc", "single_banks", "tree") else r2.fam_cols(kind, S["test"], F.ni, classes)
    m["class_tie_test"] = float(core.class_tie_rows(tie_src).mean())
    m["decision_s"] = dec_s
    return True, m, r2_jsonable(thr)


def r2_jsonable(x):
    return s55.jsonable({k: v for k, v in x.items() if not isinstance(v, np.ndarray) or v.size < 64})


# ---------------- trees ----------------

def tree_fit_score(F, c, seed, variant):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    D = F.D
    pos = F.s_bal() if variant == "m" else np.arange(len(D.cap))
    y = D.y_fit[D.cap][pos]
    if c["repr"] == "boolean":
        Xf = dc.load_rows(D.dir, "X_fit", D.cap[pos]).astype(np.float32)
        Xv, Xt = D.X_val.astype(np.float32), F.X_test.astype(np.float32)
    else:
        Xf = np.asarray(np.load(D.dir / "C_cap.npy", mmap_mode="r")[pos])
        Xv, Xt = np.load(D.dir / "C_val.npy"), np.load(D.dir / "C_test.npy")
    classes = sorted(np.unique(y).tolist())
    enc = {k: i for i, k in enumerate(classes)}
    ye = np.array([enc[k] for k in y])
    weighted = variant == "p"
    t0 = time.perf_counter()
    if c["model"] == "rf":
        p = dict(c["cfg"])
        if not weighted:
            p["class_weight"] = None
        m = RandomForestClassifier(random_state=seed, n_jobs=8, **p).fit(Xf, ye)
        size = dc.n51().packed_bytes(dc.n51().rf_compact(m))
    else:
        w = len(ye) / (len(classes) * np.bincount(ye)) if weighted else np.ones(len(classes))
        m = XGBClassifier(random_state=seed, n_jobs=8, tree_method="hist", eval_metric="mlogloss",
                          **c["cfg"]).fit(Xf, ye, sample_weight=w[ye])
        size = dc.n51().packed_bytes(dc.n51().xgb_compact(m))
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    Pt = m.predict_proba(Xt)
    score_s = time.perf_counter() - t0
    Pv = m.predict_proba(Xv)
    return {"Pv": Pv, "Pt": Pt, "classes": classes, "size": size, "train_s": fit_s, "score_s": score_s}


def tree_decision(F, T, rule, b):
    cl = np.asarray(T["classes"])
    fi = [i for i, k in enumerate(T["classes"]) if k != F.ni]

    def parts(P):
        top = np.sort(P, 1)
        return (-(top[:, -1]) if rule == "global" else -(top[:, -1] - top[:, -2])).astype(np.float64), cl[P.argmax(1)]
    nv, av = parts(T["Pv"])
    nt, at = parts(T["Pt"])
    thr = core.topk_threshold(nv, core.max_rejections(b, len(nv)))
    vp = np.where(nv > thr["theta"], UNK, av)
    tp = np.where(nt > thr["theta"], UNK, at)
    m = r2.metrics(tp[F.kt], nt[F.kt], tp[F.ut], nt[F.ut], F.y_test[F.kt], F.ni, F.fams, at[F.kt], T["Pt"][F.kt][:, fi])
    m["known_rej_cal"] = float((vp == UNK).mean())
    m["known_rej_test"] = m["known_rej"]
    m["thr_tied_cal"], m["thr_kmax"], m["thr_rejected_cal"] = thr["n_tied"], thr["kmax"], thr["n_rejected"]
    m["class_tie_test"] = float(core.class_tie_rows(T["Pt"]).mean())
    return m


# ---------------- driver ----------------

def pipe_bytes(F, c, model_bytes):
    if c.get("track"):
        return F.meta["enc_bool_bytes"] + model_bytes + s54.rejection_bytes(
            "tm", c["decision"][1], c["decision"][0], c["decision"][2], F.n_cls)
    e = F.meta["enc_bool_bytes"] if c["repr"] == "boolean" else F.meta["enc_cont_bytes"]
    return e + model_bytes + s54.rejection_bytes("tree", None, None, c["decision"][2], F.n_cls)


def same_model_alternatives(ranked, c):
    """Inner-ranked candidates using the same trained model as c (for the
    infeasible-calibration fallback)."""
    if c.get("track"):
        k = tm_mkey(c)
        return [x for x in ranked if x.get("track") and tm_mkey(x) == k and x["decision"] != c["decision"]]
    return []


def run_tm_head(F, heads, variant):
    """Train every TM model needed by heads {(system, budget): candidate} for all seeds."""
    need = {}
    for c in heads.values():
        need[tm_mkey(c)] = c
    jobs = []
    for k, c in need.items():
        for seed in SEEDS:
            jobs += tm_jobs(F, c, seed, variant)
    log(f"  {variant}: training {len(need)} TM model keys x {len(SEEDS)} seeds ({len(jobs)} jobs)")
    res = dc.train(jobs) if jobs else {}
    out = {}
    for k, c in need.items():
        for seed in SEEDS:
            tag = (variant, k, seed)
            ms, t, raw = collect_tm(res, tag, c["track"], int(c.get("epoch", 1)))
            out[(k, seed)] = TMScored(F, c["track"], ms, t, raw)
    return out


def eval_tm_candidate(F, c, ranked, scored_by_seed, cap=None):
    per_seed = {}
    for seed, sc in scored_by_seed.items():
        rep = {}
        for b in BUDGETS:
            bk = f"{b:.2f}"
            used, status = None, "failed"
            for i, cand in enumerate([c] + same_model_alternatives(ranked, c)):
                dec = tuple(cand["decision"])
                # size of the pipeline with THIS decision's rejection state (review item 11):
                # a fallback whose rejection state would break the size budget is not admissible
                if cap is not None and pipe_bytes(F, cand, sc.size) > cap:
                    continue
                ok, m, thr = evaluate_decision(F, sc.scores(dec[0]), c["track"], sc.classes, dec, b)
                if ok:
                    used, status = (dec, m, thr), ("primary" if i == 0 else "fallback")
                    break
            if used is None:
                rep[bk] = {"status": "failed", "feasible": False}
                continue
            dec, m, thr = used
            m["latency_s_per_row"] = (sc.score_s + m.pop("decision_s")) / len(F.y_test)
            rep[bk] = {"status": status, "feasible": True, "decision": list(dec), **m,
                       "size_pipeline_used": pipe_bytes(F, {"track": c["track"], "decision": list(dec)}, sc.size),
                       "sat_val": sc.sat["val"], "sat_test_known": sc.sat["test_known"],
                       "sat_test_unknown": sc.sat["test_unknown"], "threshold": thr}
        per_seed[str(seed)] = {"report": rep, "train_s": sc.train_s, "size_model": sc.size,
                               "size_pipeline": pipe_bytes(F, c, sc.size), "native": sc.native}
    return per_seed


def eval_tree_candidate(F, c, fits):
    per_seed = {}
    for seed, T in fits.items():
        rep = {}
        for b in BUDGETS:
            m = tree_decision(F, T, c["decision"][2], b)
            m["latency_s_per_row"] = T["score_s"] / len(F.y_test)
            rep[f"{b:.2f}"] = {"status": "primary", "feasible": True, "decision": c["decision"], **m}
        per_seed[str(seed)] = {"report": rep, "train_s": T["train_s"], "size_model": T["size"],
                               "size_pipeline": pipe_bytes(F, c, T["size"])}
    return per_seed


def run_fold(u, sel):
    F = Fold(u)
    out_path = P7 / DS / "outer" / f"{u.lower()}.json"
    log(f"== {u}: {len(F.y_test)} test rows ({int(F.ut.sum())} unknown), {len(F.y_val)} validation rows")
    result = {"outer": u, "seeds": SEEDS, "budgets": list(s54.BUDGETS), "systems": {},
              "encoder": F.meta["encoder_verified"], "S_bal_rows": None}
    # ---- model-specific variant, strict size budgets with fallback ----
    state = {}
    for system in SYSTEMS:
        for bname, cap in s54.BUDGETS.items():
            s = sel.get(system, {}).get(bname, {}).get(u)
            if s is None or s.get("infeasible"):
                result["systems"].setdefault(system, {})[bname] = {"p": {"status": "infeasible_inner", "pick": s}}
                continue
            state[(system, bname)] = {"ranked": [s] + s.get("fallback", []), "i": 0, "attempts": [], "cap": cap}
    tm_cache, tree_cache = {}, {}
    while True:
        heads = {k: st["ranked"][st["i"]] for k, st in state.items() if "done" not in st}
        if not heads:
            break
        tm_heads = {k: c for k, c in heads.items() if c.get("track") and
                    all((tm_mkey(c), sd) not in tm_cache for sd in SEEDS)}
        if tm_heads:
            tm_cache.update(run_tm_head(F, tm_heads, "p"))
        for k, c in heads.items():
            st = state[k]
            if c.get("track"):
                scored = {sd: tm_cache[(tm_mkey(c), sd)] for sd in SEEDS}
                sizes = [pipe_bytes(F, c, x.size) for x in scored.values()]
            else:
                tk = json.dumps([c["model"], c["repr"], c["cfg"]], sort_keys=True)
                if tk not in tree_cache:
                    tree_cache[tk] = {sd: tree_fit_score(F, c, sd, "p") for sd in SEEDS}
                scored = tree_cache[tk]
                sizes = [pipe_bytes(F, c, x["size"]) for x in scored.values()]
            st["attempts"].append({"rank": st["i"], "size_max": max(sizes)})
            if st["cap"] is not None and max(sizes) > st["cap"]:
                st["i"] += 1
                if st["i"] >= len(st["ranked"]):
                    st["done"] = True
                    result["systems"].setdefault(k[0], {})[k[1]] = {"p": {"status": "infeasible_outer_size",
                                                                          "attempts": st["attempts"]}}
                continue
            per_seed = eval_tm_candidate(F, c, st["ranked"], scored, st["cap"]) if c.get("track") else \
                eval_tree_candidate(F, c, scored)
            st["done"] = True
            result["systems"].setdefault(k[0], {})[k[1]] = {"p": {
                "status": "evaluated", "pick": {kk: v for kk, v in c.items() if kk != "fallback"},
                "rank_used": st["i"], "attempts": st["attempts"], "per_seed": per_seed}}
            log(f"  p {k[0]} {k[1]}: rank {st['i']} evaluated")
    # ---- matched variant (unrestricted picks) ----
    pos = F.s_bal()
    result["S_bal_rows"] = {"n": int(len(pos)), "n_distinct": int(len(np.unique(pos))), "file": "S_bal_pos.npy"}
    mheads = {}
    for system in SYSTEMS:
        s = sel.get(system, {}).get("unrestricted", {}).get(u)
        if s and not s.get("infeasible"):
            mheads[(system, "unrestricted")] = s
    tm_m = run_tm_head(F, {k: c for k, c in mheads.items() if c.get("track")}, "m")
    for k, c in mheads.items():
        if c.get("track"):
            scored = {sd: tm_m[(tm_mkey(c), sd)] for sd in SEEDS}
            per_seed = eval_tm_candidate(F, c, [c] + c.get("fallback", []), scored)
        else:
            per_seed = eval_tree_candidate(F, c, {sd: tree_fit_score(F, c, sd, "m") for sd in SEEDS})
        result["systems"].setdefault(k[0], {}).setdefault(k[1], {})["m"] = {
            "status": "evaluated", "pick": {kk: v for kk, v in c.items() if kk != "fallback"}, "per_seed": per_seed}
        log(f"  m {k[0]}: evaluated")
    json.dump(result, open(out_path, "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    log(f"wrote {out_path}")


def main():
    sel = json.load(open(P7 / DS / "selection.json"))["selection"]
    fams = sys.argv[2:] or s54.FAMS[DS]
    (P7 / DS / "outer").mkdir(parents=True, exist_ok=True)
    for u in fams:
        if (P7 / DS / "outer" / f"{u.lower()}.json").exists():
            log(f"{u}: done earlier")
            continue
        t0 = time.perf_counter()
        run_fold(u, sel)
        log(f"{u}: {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
