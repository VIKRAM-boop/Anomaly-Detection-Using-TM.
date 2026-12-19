"""
Revision-2 evaluation for the audit diagnostics (82_r2_diagnostics.py).

Uses only inner-loop data of a diagnostic pair (diag_common.prep); no outer
test row is read anywhere.

Data halves
  known validation rows are split, within each class, into two interleaved
  halves:
    cal   fits every score transform (zcal, range, Platt) and every threshold
          (gate tau_B, rejection thresholds), and gives the known-class part
          of the selection objective;
    rep   reporting only.
  pseudo-unknown rows of each direction: "sel" / "rep" halves (revision 1).
  A row of half "sel" pairs known = cal with pseudo-unknown = sel; a row of
  half "rep" pairs known = rep with pseudo-unknown = rep. Reported known-
  class metrics and the ACTUAL known-row rejection rate therefore come from
  rows that were not used to calibrate or select anything.

Score mechanisms (all from the ORIGINAL TM votes; openset_core)
  clipped     TM class sums clipped to [-T, T] (bank: margin of the two)
  unclipped   unclipped vote sums / margins
  zcal        unclipped, standardised per column with location / scale from
              the cal half (own-class rows), scale floored at one vote
  range       unclipped, mapped to [-1, 1] by each column's ACHIEVABLE vote
              range (sum of the negative / positive clause weights of the
              non-empty clauses)
  platt       banks only: per bank, P(bank's class | unclipped margin) by a
              one-feature logistic regression fitted on the cal half

Decision mechanisms (all calibrated jointly: one budget on the total share of
known cal rows predicted Unknown, at most floor(beta * n_cal))
  two_stage              Normal gate first (tau_B), then family novelty
                         (global / margin / classcond / relmargin)
  single_banks / single_mc   one-stage: every known class incl. Normal
  gate:reject_then_gate  novelty against every known class incl. Normal
                         (-max(normal score, best family score)) BEFORE the
                         Normal-vs-attack decision; then gate + argmax
  gate:independent       attack novelty (-best family score) for every row,
                         whatever the gate says; then gate + argmax
  gate:combined          combined normality / attack typicality (ECDFs)
  gate:branch            each gate branch judged against its own cal rows
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import diag_common as dc
import openset_core as core

UNK = 99
BUDGETS = [0.01, 0.05, 0.10]
SEL_BUDGET = 0.05
BANK_ARCHS = ["two_stage", "single_banks", "gate:reject_then_gate", "gate:independent", "gate:combined",
              "gate:branch"]
MECHS_BANKS = ["clipped", "unclipped", "zcal", "range", "platt"]
MECHS_MC = ["clipped", "unclipped", "zcal", "range"]


def split_cal(y):
    cal = np.zeros(len(y), bool)
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        cal[i[0::2]] = True
    return cal


# ============================ scores ============================

def _cls_range(m, k):
    inc, w = m["include"][k], np.asarray(m["weights"][k], dtype=np.float64)
    w = w[inc.any(axis=1)]
    return float(w[w < 0].sum()), float(w[w > 0].sum())


def vote_ranges(kind, models):
    """Achievable [lo, hi] of each unclipped score column."""
    if kind == "banks":
        out = []
        for m in models:                                   # margin = v1 - v0
            lo0, hi0 = _cls_range(m, 0)
            lo1, hi1 = _cls_range(m, 1)
            out.append((lo1 - hi0, hi1 - lo0))
        return np.array(out)
    return np.array([_cls_range(models, k) for k in range(len(models["include"]))])


def transforms(kind, V, T, own_cal, ranges, mechs):
    """V: {name: votes}, must contain "cal". -> ({mech: {name: scores}}, params)."""
    m = dc.n51()
    out, info = {}, {}
    U = {n: m._margin(v, False, T) for n, v in V.items()}
    if "clipped" in mechs:
        out["clipped"] = {n: m._margin(v, True, T) for n, v in V.items()}
    if "unclipped" in mechs:
        out["unclipped"] = U
    if "zcal" in mechs:
        mu, sd, info["zcal"] = core.standardise_params(U["cal"], own_cal)
        out["zcal"] = {n: (u - mu) / sd for n, u in U.items()}
    if "range" in mechs:
        lo, hi = ranges[:, 0], ranges[:, 1]
        w = np.maximum(hi - lo, 1.0)
        out["range"] = {n: 2 * (u - lo) / w - 1 for n, u in U.items()}
        info["range"] = ranges.tolist()
    if "platt" in mechs:
        coefs = []
        for k in range(U["cal"].shape[1]):
            x, t = U["cal"][:, k], own_cal[k].astype(int)
            s = float(x.std()) or 1.0
            if 0 < t.sum() < len(t):
                lr = LogisticRegression(C=1e4, max_iter=2000).fit((x / s)[:, None], t)
                coefs.append((s, float(lr.coef_[0, 0]), float(lr.intercept_[0])))
            else:
                coefs.append((s, 1.0, 0.0))

        def platt(u):
            return np.column_stack([1.0 / (1.0 + np.exp(-(a * u[:, k] / s + b))) for k, (s, a, b) in enumerate(coefs)])
        out["platt"] = {n: platt(u) for n, u in U.items()}
        info["platt"] = coefs
    return out, info


# ============================ decision mechanisms ============================

class GateAlt:
    """Alternative orderings of the Normal decision and the Unknown rejection
    over the bank scores [normal, families...]; calibrated on cal only."""

    def __init__(self, order, S_cal, y_cal, ni, fams):
        n51 = dc.n51()
        self.order, self.ni, self.fams = order, ni, np.asarray(fams)
        r = {"vb": S_cal[:, 0], "vf": S_cal[:, 1:], "y_val": y_cal, "families": list(fams),
             "meta": {"normal_idx": ni, "unknown_label": UNK}}
        self.base = n51.ev.Calibrated(r)
        self.tau_b = self.base.tau_b
        acc = S_cal[:, 0] >= self.tau_b
        self.pa = n51.ev.ecdf(S_cal[~acc, 1:].max(1))
        self.pn = n51.ev.ecdf(S_cal[acc, 0])
        self.S_cal = S_cal

    def closed(self, S):
        if self.order == "combined":
            pb, pa = self.base.pB(S[:, 0]), self.base.pA(S[:, 1:].max(1))
            return np.where(pb >= pa, self.ni, self.fams[S[:, 1:].argmax(1)])
        return np.where(S[:, 0] >= self.tau_b, self.ni, self.fams[S[:, 1:].argmax(1)])

    def novelty(self, S):
        vb, sk = S[:, 0], S[:, 1:].max(1)
        if self.order == "reject_then_gate":
            return -np.maximum(vb, sk)
        if self.order == "independent":
            return -sk
        if self.order == "branch":
            return np.where(vb >= self.tau_b, 1.0 - self.pn(vb), 1.0 - self.pa(sk))
        raise ValueError(self.order)

    def calibrate(self, b):
        if self.order == "combined":
            return self.base.calibrate("combined", b)
        thr = core.topk_threshold(self.novelty(self.S_cal), core.max_rejections(b, len(self.S_cal)))
        p, _ = self.predict(self.S_cal, thr)
        assert int((p == UNK).sum()) == thr["n_rejected"] <= thr["kmax"]
        return thr

    def predict(self, S, thr):
        if self.order == "combined":
            return self.base.predict("combined", S[:, 0], S[:, 1:], thr)
        nv = self.novelty(S)
        return np.where(nv > thr["theta"], UNK, self.closed(S)), nv


def deciders(arch, rule, S_cal, y_cal, ni, fams, classes):
    """-> (calibrate(b), predict(S, thr), closed(S))."""
    n51 = dc.n51()
    rr = "margin" if rule == "relmargin" else rule
    if arch == "two_stage":
        r = {"vb": S_cal[:, 0], "vf": S_cal[:, 1:], "y_val": y_cal, "families": list(fams),
             "meta": {"normal_idx": ni, "unknown_label": UNK}}
        cal = (n51.RelCal if rule == "relmargin" else n51.ev.Calibrated)(r)
        return (lambda b: cal.calibrate(rr, b), lambda S, t: cal.predict(rr, S[:, 0], S[:, 1:], t),
                lambda S: cal.predict("closed", S[:, 0], S[:, 1:], {})[0])
    if arch.startswith("gate:"):
        g = GateAlt(arch[5:], S_cal, y_cal, ni, fams)
        return g.calibrate, g.predict, g.closed
    sg = (n51.RelSingle if rule == "relmargin" else n51.ss.SingleStage)(classes, S_cal, y_cal, UNK)
    cl = np.asarray(classes)
    return (lambda b: sg.calibrate(rr, b), lambda S, t: sg.predict(rr, S, t), lambda S: cl[S.argmax(1)])


def rules_for(arch, mech):
    if arch.startswith("gate:"):
        return [arch[5:]]
    return ["global", "margin", "classcond"] + (["relmargin"] if mech == "unclipped" else [])


# ============================ metrics ============================

def metrics(vp, vnov, hp, hnov, y, ni, fams, closed_pred, fam_scores=None):
    known_f = float(precision_recall_fscore_support(y, vp, labels=list(fams), average="macro", zero_division=0)[2])
    rec = float((hp == UNK).mean()) if len(hp) else float("nan")
    tp, fp = int((hp == UNK).sum()), int((vp == UNK).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    lab = np.r_[np.zeros(len(vnov)), np.ones(len(hnov))]
    sc = np.r_[vnov, hnov]
    ok = bool(np.isfinite(sc).all() and len(hnov))
    atk = y != ni
    out = {"pu_recall": rec, "pu_precision": prec, "pu_f1": 0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec),
           "katk_f1": known_f, "J": 0.0 if rec + known_f == 0 else 2 * rec * known_f / (rec + known_f),
           "known_rej": float((vp == UNK).mean()), "normal_fa": float((vp[y == ni] != ni).mean()),
           "pu_to_normal": float((hp == ni).mean()) if len(hp) else float("nan"),
           "auroc": float(roc_auc_score(lab, sc)) if ok else float("nan"),
           "auprc": float(average_precision_score(lab, sc)) if ok else float("nan"),
           "closed_f1": float(precision_recall_fscore_support(y, closed_pred, labels=sorted([ni] + list(fams)),
                                                              average="macro", zero_division=0)[2])}
    if fam_scores is not None and atk.any():
        out["fam_sel_acc"] = float((np.asarray(fams)[fam_scores[atk].argmax(1)] == y[atk]).mean())
    return out


def nan_metrics():
    return {k: float("nan") for k in ("pu_recall", "pu_precision", "pu_f1", "katk_f1", "J", "known_rej", "normal_fa",
                                      "pu_to_normal", "auroc", "auprc", "closed_f1", "fam_sel_acc")}


def fam_cols(kind, S, ni, classes):
    if kind == "banks":
        return S[:, 1:]
    return S[:, [i for i, c in enumerate(classes) if c != ni]]


def evaluate(kind, Sm, y_cal, y_rep, dirs, ni, fams, classes, sat, archs=None, mechs=None, rules=None,
             budgets=BUDGETS):
    """Sm: {mech: {"cal", "rep", ("pu", dir, "sel"|"rep"): scores}}. Returns rows."""
    archs = archs or (BANK_ARCHS if kind == "banks" else ["single_mc"])
    rows = []
    for mech in (mechs or list(Sm)):
        S = Sm[mech]
        for arch in archs:
            for rule in (rules or rules_for(arch, mech)):
                if rule not in rules_for(arch, mech):
                    continue
                calib, pred, closed = deciders(arch, rule, S["cal"], y_cal, ni, fams, classes)
                ties = {h: float(core.class_tie_rows(fam_cols(kind, S[h], ni, classes) if arch != "single_mc"
                                                     and arch != "single_banks" else S[h]).mean())
                        for h in ("cal", "rep")}
                cpred = {h: closed(S[h]) for h in ("cal", "rep")}
                for b in budgets:
                    thr = calib(b)
                    base = {"mech": mech, "arch": arch, "rule": rule, "budget": b,
                            "feasible": bool(thr.get("feasible", True)), "thr_kmax": thr.get("kmax"),
                            "thr_rejected_cal": thr.get("n_rejected"), "thr_tied_cal": thr.get("n_tied"),
                            "min_rejected": thr.get("min_rejected")}
                    if not base["feasible"]:
                        for t in dirs:
                            for h in ("sel", "rep"):
                                rows.append({**base, "dir": t, "half": h, **nan_metrics()})
                        continue
                    kp = {h: pred(S[h], thr) for h in ("cal", "rep")}
                    for t in dirs:
                        for h, kh in (("sel", "cal"), ("rep", "rep")):
                            P = S[("pu", t, h)]
                            hp, hn = pred(P, thr)
                            yk = y_cal if kh == "cal" else y_rep
                            rows.append({**base, "dir": t, "half": h, "class_tie": ties[kh],
                                         "sat_known": sat.get(kh), "sat_pu": sat.get(("pu", t, h)),
                                         **metrics(kp[kh][0], kp[kh][1], hp, hn, yk, ni, fams, cpred[kh],
                                                   fam_cols(kind, S[kh], ni, classes))})
    return rows


# ============================ trees ============================

def tree_rows(Pm, classes, y_cal, y_rep, dirs, ni, fams, budgets=BUDGETS):
    """Pm: {"cal", "rep", ("pu", dir, half): class probabilities}; global and
    margin rules on the probabilities, thresholds on cal (strict budget)."""
    cl = np.asarray(classes)
    fi = [i for i, c in enumerate(classes) if c != ni]

    def parts(P):
        top = np.sort(P, 1)
        return top[:, -1], top[:, -1] - top[:, -2], cl[P.argmax(1)]
    rows = []
    for rule in ("global", "margin"):
        nov = {}
        for k, P in Pm.items():
            t, m, _ = parts(P)
            nov[k] = (-t if rule == "global" else -m).astype(np.float64)
        for b in budgets:
            thr = core.topk_threshold(nov["cal"], core.max_rejections(b, len(nov["cal"])))
            th = thr["theta"]
            base = {"mech": "proba", "arch": "tree", "rule": rule, "budget": b, "feasible": True,
                    "thr_kmax": thr["kmax"], "thr_rejected_cal": thr["n_rejected"], "thr_tied_cal": thr["n_tied"]}
            for t in dirs:
                for h, kh in (("sel", "cal"), ("rep", "rep")):
                    yk = y_cal if kh == "cal" else y_rep
                    a = parts(Pm[kh])[2]
                    vp = np.where(nov[kh] > th, UNK, a)
                    ha = parts(Pm[("pu", t, h)])[2]
                    hp = np.where(nov[("pu", t, h)] > th, UNK, ha)
                    rows.append({**base, "dir": t, "half": h, "class_tie": float(core.class_tie_rows(Pm[kh]).mean()),
                                 **metrics(vp, nov[kh], hp, nov[("pu", t, h)], yk, ni, fams, a, Pm[kh][:, fi])})
    return rows


# ============================ selection / summaries ============================

KEYS = ("pu_recall", "pu_precision", "pu_f1", "katk_f1", "J", "known_rej", "normal_fa", "pu_to_normal", "auroc",
        "auprc", "closed_f1", "fam_sel_acc", "class_tie", "sat_known", "sat_pu", "thr_tied_cal", "thr_kmax",
        "thr_rejected_cal")


def decision_keys(rows):
    return sorted({(r["mech"], r["arch"], r["rule"]) for r in rows})


def infeasible(rows):
    return {(r["mech"], r["arch"], r["rule"]) for r in rows if not r["feasible"]}


def J_sel(rows, dec, budget=SEL_BUDGET):
    sel = [r for r in rows if (r["mech"], r["arch"], r["rule"]) == tuple(dec) and r["half"] == "sel"
           and abs(r["budget"] - budget) < 1e-9]
    return float(np.mean([r["J"] for r in sel])) if sel else float("nan")


def best(rows, archs=None, mechs=None):
    """Best decision by mean selection-half J at 5% (directions averaged);
    decisions infeasible at any budget are not eligible."""
    bad = infeasible(rows)
    cand = [d for d in decision_keys(rows) if d not in bad and (archs is None or d[1] in archs)
            and (mechs is None or d[0] in mechs)]
    sc = [(J_sel(rows, d), d) for d in cand]
    sc = [x for x in sc if np.isfinite(x[0])]
    return max(sc) if sc else (float("nan"), None)


def best_at(rows, budget, archs=None):
    """Fallback selector (revision 3, Task 1c): the best decision that is
    FEASIBLE at this budget, by mean selection-half J at this budget. Uses
    only the selection half (cal known rows, sel pseudo-unknown rows) of the
    same model, so no reported (rep) row influences it."""
    sc = []
    for d in decision_keys(rows):
        if archs is not None and d[1] not in archs:
            continue
        sel = [r for r in rows if (r["mech"], r["arch"], r["rule"]) == d and r["half"] == "sel"
               and abs(r["budget"] - budget) < 1e-9]
        if not sel or not all(r["feasible"] for r in sel):
            continue
        J = float(np.mean([r["J"] for r in sel]))
        if np.isfinite(J):
            sc.append((J, d))
    return max(sc) if sc else (float("nan"), None)


def seed_report(rows, dec, archs=None):
    """summary() of the selected decision for one seed, with infeasible
    budgets handled explicitly: status 'primary' (selected decision
    feasible), 'fallback' (infeasible; replaced by best_at() on this seed's
    selection half; the replacement is recorded) or 'failed' (no feasible
    decision at that budget)."""
    rep = summary(rows, dec) if dec else {}
    for b in BUDGETS:
        k = f"{b:.2f}"
        r = rep.get(k)
        if r is not None and r.get("feasible"):
            r["status"] = "primary"
            continue
        J, fb = best_at(rows, b, archs)
        if fb is None:
            rep[k] = {"feasible": False, "status": "failed", "primary_decision": list(dec) if dec else None}
            continue
        rf = summary(rows, fb)[k]
        rf.update({"status": "fallback", "fallback_decision": list(fb), "fallback_J_sel": J,
                   "primary_decision": list(dec) if dec else None,
                   "primary_min_rejected": (r or {}).get("min_rejected")})
        rep[k] = rf
    return rep


def summary(rows, dec, half="rep"):
    """Per budget: mean over directions of every metric, plus per-direction
    pseudo-unknown recall."""
    out = {}
    for b in BUDGETS:
        sel = [r for r in rows if (r["mech"], r["arch"], r["rule"]) == tuple(dec) and r["half"] == half
               and abs(r["budget"] - b) < 1e-9]
        if not sel:
            continue
        out[f"{b:.2f}"] = {k: float(np.nanmean([r[k] for r in sel if r.get(k) is not None]))
                           for k in KEYS if any(r.get(k) is not None for r in sel)}
        out[f"{b:.2f}"]["feasible"] = all(r["feasible"] for r in sel)
        out[f"{b:.2f}"]["pu_recall_by_dir"] = {r["dir"]: r["pu_recall"] for r in sel}
    return out


def compact(rows):
    """Direction-averaged rows (both halves) for storage."""
    out = []
    for d in decision_keys(rows):
        for h in ("sel", "rep"):
            for b in BUDGETS:
                sel = [r for r in rows if (r["mech"], r["arch"], r["rule"]) == d and r["half"] == h
                       and abs(r["budget"] - b) < 1e-9]
                if sel:
                    out.append({"mech": d[0], "arch": d[1], "rule": d[2], "half": h, "budget": b,
                                "feasible": all(r["feasible"] for r in sel),
                                **{k: round(float(np.nanmean([r[k] for r in sel if r.get(k) is not None])), 6)
                                   for k in KEYS if any(r.get(k) is not None for r in sel)}})
    return out


# ============================ Tasks 3 and 4: original vs perturbed scores ============================

def perturbation_effects(kind, Vval, Vpu, T, y_val, ni, fams, classes, rules=("global", "margin", "classcond")):
    """Phase 6's layout (calibration on the whole known validation array,
    one jitter stream per array) on the SAME trained models:

      A  corrected: original scores, corrected calibrators
      B  original calibrators' input perturbed: Phase 6's jittered scores
         (zcal standardised after the jitter), corrected calibrators
      C  Phase 6 exactly: jittered scores, legacy calibrators

    A vs B isolates the perturbation; A vs C is the whole change. Reported:
    share of rows whose closed-set class differs, share whose Unknown
    decision differs (5%), order dependence of C (pseudo-unknown array
    permuted), and for zcal the parameter / score / margin differences."""
    n51 = dc.n51()
    own = ([y_val == ni] + [y_val == c for c in fams]) if kind == "banks" else [y_val == c for c in classes]
    A = n51.mech_scores(Vval, Vpu, T, y_val, own)
    B = n51.mech_scores_legacy(Vval, Vpu, T, y_val, own)
    perm = np.random.default_rng(0).permutation(len(Vpu[0]))
    Bp = n51.mech_scores_legacy(Vval, [Vpu[0][perm]] + list(Vpu[1:]), T, y_val, own)
    archs = ["two_stage", "single_banks"] if kind == "banks" else ["single_mc"]
    out = {}
    for mech in ("clipped", "unclipped", "zcal"):
        (av, ap), (bv, bp), (pv, pp) = A[mech], B[mech], Bp[mech]
        for arch in archs:
            cls = ([ni] + list(fams)) if arch == "single_banks" else classes
            for rule in rules:
                res = {}
                for tag, (sv, sp), leg in (("A", (av, ap), False), ("B", (bv, bp), False), ("C", (bv, bp), True),
                                           ("Cperm", (pv, pp), True)):
                    if arch == "two_stage":
                        r = {"vb": sv[:, 0], "vf": sv[:, 1:], "y_val": y_val, "families": list(fams),
                             "meta": {"normal_idx": ni, "unknown_label": UNK}}
                        cal = (n51.ev.CalibratedLegacy if leg else n51.ev.CalibratedV2)(r)
                        thr = cal.calibrate(rule, SEL_BUDGET)
                        f = lambda S: cal.predict(rule, S[:, 0], S[:, 1:], thr)[0]
                        fc = lambda S: cal.predict("closed", S[:, 0], S[:, 1:], {})[0]
                    else:
                        sg = (n51.ss.SingleStageLegacy if leg else n51.ss.SingleStageV2)(cls, sv, y_val, UNK)
                        thr = sg.calibrate(rule, SEL_BUDGET)
                        f = lambda S: sg.predict(rule, S, thr)[0]
                        fc = lambda S: np.asarray(cls)[S.argmax(1)]
                    feas = thr.get("feasible", True)
                    res[tag] = {"feasible": feas, "closed_val": fc(sv), "closed_pu": [fc(x) for x in sp],
                                "dec_val": f(sv) if feas else None, "dec_pu": [f(x) for x in sp] if feas else None}
                key = f"{mech}|{arch}|{rule}"
                e = {"n_val": int(len(y_val)), "n_pu": int(sum(len(x) for x in Vpu))}
                for x, y in (("A", "B"), ("A", "C")):
                    X, Y = res[x], res[y]
                    e[f"closed_diff_{x}{y}_val"] = float((X["closed_val"] != Y["closed_val"]).mean())
                    e[f"closed_diff_{x}{y}_pu"] = float(np.mean(np.concatenate(
                        [a != b for a, b in zip(X["closed_pu"], Y["closed_pu"])])))
                    if X["feasible"] and Y["feasible"]:
                        e[f"unk_diff_{x}{y}_val"] = float(((X["dec_val"] == UNK) != (Y["dec_val"] == UNK)).mean())
                        e[f"unk_diff_{x}{y}_pu"] = float(np.mean(np.concatenate(
                            [(a == UNK) != (b == UNK) for a, b in zip(X["dec_pu"], Y["dec_pu"])])))
                        e[f"any_diff_{x}{y}_val"] = float((X["dec_val"] != Y["dec_val"]).mean())
                    e[f"feasible_{x}"], e[f"feasible_{y}"] = X["feasible"], Y["feasible"]
                    if X["feasible"]:
                        e[f"known_rej_{x}"] = float((X["dec_val"] == UNK).mean())
                    if Y["feasible"]:
                        e[f"known_rej_{y}"] = float((Y["dec_val"] == UNK).mean())
                C, Cp = res["C"], res["Cperm"]
                if C["feasible"] and Cp["feasible"]:
                    e["legacy_order_dependence_pu"] = float((C["dec_pu"][0][perm] != Cp["dec_pu"][0]).mean())
                e["legacy_order_dependence_closed_pu"] = float((C["closed_pu"][0][perm] != Cp["closed_pu"][0]).mean())
                e["class_tie_val"] = float(core.class_tie_rows(av[:, 1:] if arch == "two_stage" else av).mean())
                out[key] = e
    # Task 4: standardisation
    _, info = n51.mech_scores(Vval, Vpu, T, y_val, own, return_params=True)
    U = n51._margin(Vval, False, T)
    J = U + np.random.default_rng(1).uniform(0, 1e-3, U.shape)          # Phase 6's validation jitter
    mu_l = np.array([J[own[k], k].mean() if own[k].sum() >= 20 else J[:, k].mean() for k in range(J.shape[1])])
    sd_l = np.maximum(np.array([J[own[k], k].std() if own[k].sum() >= 20 else J[:, k].std()
                                for k in range(J.shape[1])]), 1e-6)
    za, zb = A["zcal"][0], B["zcal"][0]
    top_a, top_b = np.sort(za, 1), np.sort(zb, 1)
    out["_zcal"] = {"mu_corrected": info["mu"], "sd_corrected": info["sd"], "sd_floored": info["sd_floored"],
                    "mu_legacy": mu_l.tolist(), "sd_legacy": sd_l.tolist(),
                    "raw_sd_own": [float(U[own[k], k].std()) if own[k].sum() >= 20 else float(U[:, k].std())
                                   for k in range(U.shape[1])],
                    "max_abs_dz": float(np.abs(za - zb).max()),
                    "mean_abs_dz_by_col": np.abs(za - zb).mean(0).tolist(),
                    "margin_median_corrected": float(np.median(top_a[:, -1] - top_a[:, -2])),
                    "margin_median_legacy": float(np.median(top_b[:, -1] - top_b[:, -2])),
                    "zero_margin_share_corrected": float((top_a[:, -1] == top_a[:, -2]).mean()),
                    "zero_margin_share_legacy": float((top_b[:, -1] == top_b[:, -2]).mean()),
                    "z_sd_by_col_corrected": za.std(0).tolist(), "z_sd_by_col_legacy": zb.std(0).tolist()}
    return out


def zcal_compare_rows(kind, Vval, Vpu, T, y_val, ni, fams, classes):
    """Task 4: the same trained models and the same (corrected) calibrators,
    with Phase 6's zcal (fitted on jittered scores) vs the corrected zcal.
    Pseudo-unknown metrics at 1/5/10% on Phase 6's layout."""
    n51 = dc.n51()
    own = ([y_val == ni] + [y_val == c for c in fams]) if kind == "banks" else [y_val == c for c in classes]
    out = {}
    for tag, f in (("corrected", n51.mech_scores), ("legacy", n51.mech_scores_legacy)):
        vs, ps = f(Vval, Vpu, T, y_val, own)["zcal"]
        archs = ["two_stage", "single_banks"] if kind == "banks" else ["single_mc"]
        for arch in archs:
            cls = ([ni] + list(fams)) if arch == "single_banks" else classes
            for rule in ("global", "margin", "classcond"):
                for b in BUDGETS:
                    if arch == "two_stage":
                        r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": list(fams),
                             "meta": {"normal_idx": ni, "unknown_label": UNK}}
                        cal = n51.ev.CalibratedV2(r)
                        thr = cal.calibrate(rule, b)
                        f2 = lambda S: cal.predict(rule, S[:, 0], S[:, 1:], thr)
                        fc = lambda S: cal.predict("closed", S[:, 0], S[:, 1:], {})[0]
                    else:
                        sg = n51.ss.SingleStageV2(cls, vs, y_val, UNK)
                        thr = sg.calibrate(rule, b)
                        f2 = lambda S: sg.predict(rule, S, thr)
                        fc = lambda S: np.asarray(cls)[S.argmax(1)]
                    k = f"{tag}|{arch}|{rule}|{b:.2f}"
                    if not thr.get("feasible", True):
                        out[k] = {"feasible": False}
                        continue
                    vp, vn = f2(vs)
                    hp = np.concatenate([f2(P)[0] for P in ps])
                    hn = np.concatenate([f2(P)[1] for P in ps])
                    out[k] = {"feasible": True, **metrics(vp, vn, hp, hn, y_val, ni, fams, fc(vs),
                                                          fam_cols(kind, vs, ni, classes))}
    return out


def bank_scale_stats(Vcal, T, y_cal, ni, fams, ranges):
    """Task 5: how differently the independently trained banks score their
    own rows and the other rows (unclipped margins, cal half)."""
    m = dc.n51()._margin(Vcal, False, T)
    out = []
    for k, c in enumerate([ni] + list(fams)):
        pos, neg = m[y_cal == c, k], m[y_cal != c, k]
        q = lambda x: np.percentile(x, [5, 25, 50, 75, 95]).tolist() if len(x) else []
        out.append({"class": int(c), "n_pos": int(len(pos)), "pos_mean": float(pos.mean()) if len(pos) else None,
                    "pos_sd": float(pos.std()) if len(pos) else None, "pos_q": q(pos),
                    "neg_mean": float(neg.mean()), "neg_sd": float(neg.std()), "neg_q": q(neg),
                    "range": ranges[k].tolist(),
                    "sat_share": float((np.abs(Vcal[:, k, :]) > T).any(1).mean())})
    return out
