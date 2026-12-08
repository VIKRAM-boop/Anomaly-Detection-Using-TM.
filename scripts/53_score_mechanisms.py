"""
Phase 6, Task 2 (stage B): do score clipping and saturation limit the TM?

Uses the EXISTING trained models only (votes from 50_score_votes.py), so the
training procedure is held fixed and only the scoring mechanism changes:

  clipped     class sums clipped to [-T, T] (Phase 5; reproduced exactly,
              including its tie-break jitter)
  unclipped   signed clause-vote sums, no clip
  normalised  unclipped votes / active weight (sum of |weight| over non-
              empty clauses; for a bank margin, both classes' together)
  relmargin   top-two margin of unclipped votes / (|s1| + |s2| + 1)
              (margin rule only)
  zcal        validation-calibrated: z-score of the unclipped score on the
              bank's / class's own known validation rows

Each mechanism goes through Phase 5's decisions (two-stage, single-stage over
the banks, single-stage multi-class; rules global, classcond, margin) and
Phase 5's metric code (30_task2_compare.evaluate / summarise): unknown
recall / precision, known-attack macro F1, known rejection, Normal false
alarms, AUROC / AUPRC, at 1/5/10%, mean +/- std over seeds of the family
average, and micro-pooled.

Also per mechanism, from the scores BEFORE any tie-break jitter:
  ties        share of validation / test rows whose novelty score equals the
              calibrated threshold (rejection, and the two-stage gate), i.e.
              decisions that only the random tie-break settles; and the
              validation rejection actually reached without tie-break
  saturation  share of rows whose scores hit the clip (any bank / class;
              the decisive family score; the gate score), by group
  distribution quantiles of the decisive support score by group (Normal,
              known attack, unknown) and histograms for one fold

Writes <data>/phase6/score_mechanisms[_cic].json and plots to
<data>/phase6/plots/.

Usage: 53_score_mechanisms.py [unsw|cic]
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DS = sys.argv[1] if len(sys.argv) > 1 else "unsw"
if DS == "cic":
    os.environ["TM_FAMILIES"] = "Bot,BruteForce,DDoS,DoS,PortScan,WebAttack"
DATA = Path.home() / "tm_scratch" / ("data_v2" if DS == "unsw" else "data_cic")
os.environ["TM_DATA_DIR"] = str(DATA)

def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

t2 = _load("t2", "30_task2_compare.py")
ss, ev = t2.ss, t2.ev
UNK = 99
SEEDS = [7, 42, 99, 1234, 2024]
STRATEGIES = ["smote", "none"] if DS == "unsw" else ["smote"]
MECHS = ["clipped", "unclipped", "normalised", "relmargin", "zcal"]
BUDGETS = t2.BUDGETS

class RelCal(ev.Calibrated):
    def parts(self, b, f):
        s_known, _, best, gated = super().parts(b, f)
        top = np.sort(f, axis=1)
        return s_known, (top[:, -1] - top[:, -2]) / (np.abs(top[:, -1]) + np.abs(top[:, -2]) + 1.0), best, gated

class RelSingle(ss.SingleStage):
    def parts(self, s):
        top = np.sort(s, axis=1)
        j = s.argmax(1)
        return top[:, -1], (top[:, -1] - top[:, -2]) / (np.abs(top[:, -1]) + np.abs(top[:, -2]) + 1.0), \
            self.classes[j], j

def rules_for(mech):
    return ["margin"] if mech == "relmargin" else ["global", "classcond", "margin"]

# ---------------- scores ----------------

def bank_scores(d):
    """{mech: {"raw": (vb, vf, tb, tf, hb, hf), "jit": (...)}}, y_val, meta, sat info."""
    meta = json.load(open(d / "votes_meta.json"))
    T = meta["T"]
    V = {p: np.load(d / f"votes_{p}.npy").astype(np.float64) for p in ("val", "test", "valheld")
         if (d / f"votes_{p}.npy").exists()}
    aw = np.array(meta["active_weight"]).sum(1)          # per bank, both classes
    def marg(X, mode):
        if mode == "clipped":
            c = np.clip(X, -T, T)
            return c[..., 1] - c[..., 0]
        return X[..., 1] - X[..., 0]
    out = {}
    for mech in MECHS:
        mode = "clipped" if mech == "clipped" else "unclipped"
        raw = {p: marg(X, mode) for p, X in V.items()}
        # Phase 5's jitter: one rng(0) stream over vb, tb, vf, tf; valheld 11 / 12
        rng = np.random.default_rng(0)
        jit = {}
        jit["vb"] = raw["val"][:, 0] + rng.uniform(0, 1e-3, raw["val"][:, 0].shape)
        jit["tb"] = raw["test"][:, 0] + rng.uniform(0, 1e-3, raw["test"][:, 0].shape)
        jit["vf"] = raw["val"][:, 1:] + rng.uniform(0, 1e-3, raw["val"][:, 1:].shape)
        jit["tf"] = raw["test"][:, 1:] + rng.uniform(0, 1e-3, raw["test"][:, 1:].shape)
        if "valheld" in raw:
            jit["hb"] = raw["valheld"][:, 0] + np.random.default_rng(11).uniform(0, 1e-3, len(raw["valheld"]))
            jit["hf"] = raw["valheld"][:, 1:] + np.random.default_rng(12).uniform(0, 1e-3, raw["valheld"][:, 1:].shape)
        rawd = {"vb": raw["val"][:, 0], "tb": raw["test"][:, 0], "vf": raw["val"][:, 1:],
                "tf": raw["test"][:, 1:]}
        if "valheld" in raw:
            rawd["hb"], rawd["hf"] = raw["valheld"][:, 0], raw["valheld"][:, 1:]
        out[mech] = {"raw": rawd, "jit": jit}
    return out, V, T, aw

def transform_banks(sc, mech, aw, y_val, ni, fams):
    """Apply normalised / zcal on top of the unclipped scores (both raw and
    jittered: monotone per bank, so the jitter never reorders)."""
    if mech == "normalised":
        for key in ("raw", "jit"):
            for k in list(sc[key]):
                sc[key][k] = sc[key][k] / (aw[0] if k.endswith("b") else aw[1:])
    if mech == "zcal":
        own = [y_val == ni] + [y_val == c for c in fams]
        vs = np.column_stack([sc["raw"]["vb"], sc["raw"]["vf"]])
        mu = np.array([vs[o, j].mean() if o.sum() >= 20 else vs[:, j].mean() for j, o in enumerate(own)])
        sd = np.array([vs[o, j].std() if o.sum() >= 20 else vs[:, j].std() for j, o in enumerate(own)])
        sd = np.maximum(sd, 1e-9)
        for key in ("raw", "jit"):
            for k in list(sc[key]):
                sc[key][k] = (sc[key][k] - (mu[0] if k.endswith("b") else mu[1:])) / \
                    (sd[0] if k.endswith("b") else sd[1:])
    return sc

# ---------------- ties ----------------

def straddle(key, decided, mask):
    """Rows (within mask) whose raw score value also occurs on the other side
    of the decision: only the tie-break jitter separates them."""
    k, d = key[mask], decided[mask]
    both = np.intersect1d(np.unique(k[d]), np.unique(k[~d]))
    out = np.zeros(len(key), bool)
    out[mask] = np.isin(k, both)
    return out

def raw_key(rule, f_raw, f_jit, pred_rel=False):
    top = np.sort(f_raw, axis=1)
    if rule == "global":
        return top[:, -1]
    if rule == "margin":
        if pred_rel:
            return (top[:, -1] - top[:, -2]) / (np.abs(top[:, -1]) + np.abs(top[:, -2]) + 1.0)
        return top[:, -1] - top[:, -2]
    j = f_jit.argmax(1)            # classcond: the decision's class and its own raw score
    return f_raw[np.arange(len(j)), j] + j * 1e6

def tie_stats_two(cal, thr, rule, J, R, mech):
    out = {}
    for part, (bj, fj, br, fr) in (("val", (J["vb"], J["vf"], R["vb"], R["vf"])),
                                   ("test", (J["tb"], J["tf"], R["tb"], R["tf"]))):
        pred, _ = cal.predict(rule, bj, fj, thr)
        gated = bj < cal.tau_b
        out[f"{part}_tie_gate"] = float(straddle(br, gated, np.ones(len(br), bool)).mean())
        rej = pred == UNK
        out[f"{part}_tie_reject"] = float(straddle(raw_key(rule, fr, fj, mech == "relmargin"), rej, gated).mean())
        out[f"{part}_tie_any"] = float((straddle(br, gated, np.ones(len(br), bool)) |
                                        straddle(raw_key(rule, fr, fj, mech == "relmargin"), rej, gated)).mean())
    return out

def tie_stats_single(sgl, thr, rule, sj_val, sj_test, sr_val, sr_test, mech):
    out = {}
    for part, (sj, sr) in (("val", (sj_val, sr_val)), ("test", (sj_test, sr_test))):
        pred, _ = sgl.predict(rule, sj, thr)
        t = straddle(raw_key(rule, sr, sj, mech == "relmargin"), pred == UNK, np.ones(len(sr), bool))
        out[f"{part}_tie_reject"] = float(t.mean())
        out[f"{part}_tie_any"] = float(t.mean())
    return out

# ---------------- per run ----------------

def groups(y, ni):
    return {"normal": y == ni, "known_attack": (y != ni) & (y != UNK), "unknown": y == UNK}

QS = [0.05, 0.25, 0.5, 0.75, 0.95]

def qstats(x, g):
    return {k: (np.quantile(x[m], QS).tolist() if m.sum() else None) for k, m in g.items()}

def run_banks(args):
    fam, seed, st = args
    sfx = "" if st == "smote" else f"_{st}"
    d = DATA / f"banks_medium_{fam}{sfx}_s{seed}"
    if not (d / "votes_meta.json").exists():
        return None
    r0 = ev.load_run(d, DATA)
    ni, fams = r0["meta"]["normal_idx"], list(r0["families"])
    y_val, y_test = r0["y_val"], r0["y_test"]
    classes = [ni] + fams
    base, V, T, aw = bank_scores(d)
    # Phase 5 reproduced exactly by the clipped mechanism
    assert np.allclose(base["clipped"]["jit"]["vb"], r0["vb"]) and np.allclose(base["clipped"]["jit"]["tf"], r0["tf"])
    gt = groups(y_test, ni)
    # saturation on test, by group
    Vt = V["test"]
    sat_any = (np.abs(Vt) > T).any(axis=(1, 2))
    clipped_t = np.clip(Vt, -T, T)
    mt = clipped_t[..., 1] - clipped_t[..., 0]
    top_fam = mt[:, 1:].max(1)
    sat = {k: {"any_bank": float(sat_any[m].mean()), "top_family_at_2T": float((top_fam[m] >= 2 * T).mean()),
               "gate_at_bound": float((np.abs(mt[m, 0]) >= 2 * T).mean()),
               "top_family_bank_clipped": float((np.abs(Vt[m, 1:][np.arange(m.sum()), mt[m, 1:].argmax(1)]) > T)
                                               .any(1).mean())} for k, m in gt.items() if m.sum()}
    res, ties, dist = {}, {}, {}
    for mech in MECHS:
        sc = transform_banks({k: dict(v) for k, v in base["unclipped" if mech != "clipped" else "clipped"].items()},
                             mech, aw, y_val, ni, fams)
        J, R = sc["jit"], sc["raw"]
        rj = {"vb": J["vb"], "vf": J["vf"], "tb": J["tb"], "tf": J["tf"], "y_val": y_val, "y_test": y_test,
              "meta": r0["meta"], "families": fams}
        rr = {**rj, "vb": R["vb"], "vf": R["vf"], "tb": R["tb"], "tf": R["tf"]}
        vh = (J["hb"], J["hf"]) if "hb" in J else None
        Cls = RelCal if mech == "relmargin" else ev.Calibrated
        SCls = RelSingle if mech == "relmargin" else ss.SingleStage
        dec2, decs = {}, {}
        cal = Cls(rj)
        vs, ts = np.column_stack([J["vb"], J["vf"]]), np.column_stack([J["tb"], J["tf"]])
        hs = np.column_stack(vh) if vh is not None else None
        sgl = SCls(classes, vs, y_val, UNK)
        for rule in rules_for(mech):
            for b in BUDGETS:
                thr = cal.calibrate(rule, b)
                vp, _ = cal.predict(rule, J["vb"], J["vf"], thr)
                tp, nov = cal.predict(rule, J["tb"], J["tf"], thr)
                hp = cal.predict(rule, vh[0], vh[1], thr)[0] if vh is not None else None
                dec2[(rule, t2.bkey(b))] = (vp, hp, tp, nov)
                ties[(mech, "two_stage", rule, t2.bkey(b))] = tie_stats_two(cal, thr, rule, J, R, mech)
                thr = sgl.calibrate(rule, b)
                vp, _ = sgl.predict(rule, vs, thr)
                tp, nov = sgl.predict(rule, ts, thr)
                hp = sgl.predict(rule, hs, thr)[0] if hs is not None else None
                decs[(rule, t2.bkey(b))] = (vp, hp, tp, nov)
                ties[(mech, "single_banks", rule, t2.bkey(b))] = tie_stats_single(
                    sgl, thr, rule, vs, ts, np.column_stack([R["vb"], R["vf"]]),
                    np.column_stack([R["tb"], R["tf"]]), mech)
        res[("two_stage", f"{st}|{mech}")] = t2.evaluate(dec2, y_val, y_test, ni, fams, classes)
        res[("single_banks", f"{st}|{mech}")] = t2.evaluate(decs, y_val, y_test, ni, fams, classes)
        dist[mech] = {"top_family": qstats(R["tf"].max(1), gt), "gate": qstats(R["tb"], gt)}
    return ("banks", fam, seed, st, res, ties, sat, dist)

def run_mc(args):
    fam, seed, st = args
    sfx = "" if st == "smote" else f"_{st}"
    d = DATA / f"single_medium_{fam}{sfx}_s{seed}"
    if not (d / "votes_meta.json").exists():
        return None
    meta = json.load(open(d / "meta.json"))
    vm = json.load(open(d / "votes_meta.json"))
    T = vm["T"]
    aw = np.array(vm["active_weight"])
    classes = meta["classes"]
    ni = meta["normal_idx"]
    fams = [c for c in classes if c != ni]
    src = DATA / f"openset_medium_{fam}"
    y_val = np.load(src / "y_val.npy").astype(np.int64)
    y_test = np.load(src / "y_test.npy").astype(np.int64)
    V = {p: np.load(d / f"votes_{p}.npy").astype(np.float64) for p in ("val", "test", "valheld")
         if (d / f"votes_{p}.npy").exists()}
    gt = groups(y_test, ni)
    sat = {k: {"any_class": float((np.abs(V["test"][m]) > T).any(1).mean()),
               "top_class_at_T": float((np.clip(V["test"][m], -T, T).max(1) >= T).mean())}
           for k, m in gt.items() if m.sum()}
    res, ties, dist = {}, {}, {}
    for mech in MECHS:
        raw = {p: (np.clip(X, -T, T) if mech == "clipped" else X.copy()) for p, X in V.items()}
        # Phase 5's jitter for multi-class: rng(0) over val then test; valheld seed 13
        rng = np.random.default_rng(0)
        jit = {"val": raw["val"] + rng.uniform(0, 1e-3, raw["val"].shape)}
        jit["test"] = raw["test"] + rng.uniform(0, 1e-3, raw["test"].shape)
        if "valheld" in raw:
            jit["valheld"] = raw["valheld"] + np.random.default_rng(13).uniform(0, 1e-3, raw["valheld"].shape)
        if mech == "normalised":
            raw = {p: x / aw for p, x in raw.items()}
            jit = {p: x / aw for p, x in jit.items()}
        if mech == "zcal":
            own = [y_val == c for c in classes]
            mu = np.array([raw["val"][o, j].mean() if o.sum() >= 20 else raw["val"][:, j].mean() for j, o in enumerate(own)])
            sd = np.maximum(np.array([raw["val"][o, j].std() if o.sum() >= 20 else raw["val"][:, j].std()
                                      for j, o in enumerate(own)]), 1e-9)
            raw = {p: (x - mu) / sd for p, x in raw.items()}
            jit = {p: (x - mu) / sd for p, x in jit.items()}
        SCls = RelSingle if mech == "relmargin" else ss.SingleStage
        sgl = SCls(classes, jit["val"], y_val, UNK)
        dec = {}
        for rule in rules_for(mech):
            for b in BUDGETS:
                thr = sgl.calibrate(rule, b)
                vp, _ = sgl.predict(rule, jit["val"], thr)
                tp, nov = sgl.predict(rule, jit["test"], thr)
                hp = sgl.predict(rule, jit["valheld"], thr)[0] if "valheld" in jit else None
                dec[(rule, t2.bkey(b))] = (vp, hp, tp, nov)
                ties[(mech, "single_mc", rule, t2.bkey(b))] = tie_stats_single(
                    sgl, thr, rule, jit["val"], jit["test"], raw["val"], raw["test"], mech)
        res[("single_mc", f"{st}|{mech}")] = t2.evaluate(dec, y_val, y_test, ni, fams, classes)
        dist[mech] = {"top_class": qstats(raw["test"].max(1), gt)}
    return ("mc", fam, seed, st, res, ties, sat, dist)

def hist_plot(out_dir):
    fam = "dos" if DS == "unsw" else "portscan"
    d = DATA / f"banks_medium_{fam}_s42"
    meta = json.load(open(d / "banks_meta.json"))
    ni = meta["normal_idx"]
    y = np.load(DATA / f"openset_medium_{fam}" / "y_test.npy").astype(np.int64)
    V = np.load(d / "votes_test.npy").astype(np.float64)
    T = json.load(open(d / "votes_meta.json"))["T"]
    c = np.clip(V, -T, T)
    panels = [("clipped: top family-bank score", (c[..., 1] - c[..., 0])[:, 1:].max(1)),
              ("unclipped: top family-bank score", (V[..., 1] - V[..., 0])[:, 1:].max(1)),
              ("clipped: normality-bank score", (c[..., 1] - c[..., 0])[:, 0]),
              ("unclipped: normality-bank score", (V[..., 1] - V[..., 0])[:, 0])]
    g = groups(y, ni)
    data = {"title": f"{'UNSW-NB15' if DS == 'unsw' else 'CICIDS2017'}, held out {fam}, seed 42, test rows (T = {T})",
            "panels": []}
    for title, x in panels:
        bins = np.linspace(x.min(), x.max(), 80)
        data["panels"].append({"title": title, "bins": bins.tolist(),
                               "groups": {k: np.histogram(x[m], bins=bins, density=True)[0].tolist()
                                          for k, m in g.items()}})
    json.dump(data, open(out_dir.parent / f"score_histograms_{DS}.json", "w"))
    import phase6_plots
    phase6_plots.draw_score_hist(data, out_dir / f"score_distributions_{DS}.png")

def main():
    fams = t2.FAMILIES
    jobs = [(f, s, st) for st in STRATEGIES for f in fams for s in SEEDS]
    with mp.get_context("fork").Pool(4) as pool:
        outs = [o for o in pool.map(run_banks, jobs, chunksize=1) if o] + \
               [o for o in pool.map(run_mc, jobs, chunksize=1) if o]
    res, ties, sat, dist = {}, {}, {}, {}
    for kind, fam, seed, st, r, tz, s, dz in outs:
        for (arch, var), e in r.items():
            res.setdefault((arch, var), {}).setdefault(fam, {})[seed] = e
        for k, v in tz.items():
            ties.setdefault(f"{st}|{'|'.join(k)}", []).append(v)
        sat.setdefault(f"{kind}|{st}", []).append(s)
        if seed == 42:
            dist.setdefault(f"{kind}|{st}", {})[fam] = dz
    summary, per_seed = {}, {}
    for (arch, var) in res:
        st, mech = var.split("|")
        for rule in rules_for(mech):
            name = f"{arch} {st} {mech} {rule}"
            summary[name] = t2.summarise(res, {f: (arch, var, rule) for f in fams}, SEEDS)
            per_seed[name] = {}
            for b in t2.BUDGETS:
                bk = t2.bkey(b)
                for sd in SEEDS:
                    ms = [res[(arch, var)].get(f, {}).get(sd, {}).get(f"{rule}|{bk}") for f in fams]
                    if all(m is not None for m in ms):
                        per_seed[name].setdefault(bk, {})[str(sd)] = {
                            k: float(np.mean([m[k] for m in ms])) for k in
                            ("unknown_recall", "unknown_precision", "known_attack_macro_f1", "known_rejection",
                             "normal_false_alarm", "auroc", "auprc")}
    tie_mean = {k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in ties.items()}
    sat_mean = {}
    for k, lst in sat.items():
        sat_mean[k] = {g: {m: float(np.mean([x[g][m] for x in lst if g in x])) for m in lst[0][g]}
                       for g in lst[0]}
    out_dir = DATA / "phase6"
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    json.dump({"dataset": DS, "seeds": SEEDS, "summary": summary, "per_seed": per_seed, "ties": tie_mean, "saturation": sat_mean,
               "distributions_seed42": dist}, open(out_dir / f"score_mechanisms{'_cic' if DS == 'cic' else ''}.json", "w"),
              default=float)
    hist_plot(out_dir / "plots")
    print(f"{'system':<48}{'unk.rec':>9}{'prec':>7}{'atkF1':>7}{'AUROC':>7}{'tieT':>7}   (5%)")
    for name, s in summary.items():
        if "0.05" not in s:
            continue
        fa = s["0.05"]["family_average"]
        a, st, mech, rule = name.split()
        tk = f"{st}|{mech}|{a}|{rule}|0.05"
        tie = tie_mean.get(tk, {}).get("test_tie_any", float("nan"))
        print(f"{name:<48}{fa['unknown_recall'][0]:>9.1%}{fa['unknown_precision'][0]:>7.1%}"
              f"{fa['known_attack_macro_f1'][0]:>7.3f}{fa['auroc'][0]:>7.3f}{tie:>7.1%}")
    print(json.dumps(sat_mean, indent=1))

if __name__ == "__main__":
    main()
