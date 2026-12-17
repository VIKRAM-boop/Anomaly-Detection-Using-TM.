"""
TM implementation audit, revision 2: settle exactly whether the Phase 6
picks that the row-count criterion of 77_budget_reselect.py cannot classify
are feasible under the corrected calibration.

77 (criterion "rows") excludes a candidate when a stored legacy inner row
rejects more than floor(beta * n_val) + 1 validation rows. A class-
conditional row exactly ONE row over is ambiguous in stored results: it is
what a feasible legacy calibration produces (round() / upper bisection end),
but also what an infeasible one exceeding by one row would produce. For every
pick of the revision-2 retrospective selection that is class-conditional and
has such a row, this script

  1. rebuilds every inner pair {u, v} of its outer fold u with 51's own code
     and retrains the candidate's models exactly as 51 did (seed 42, the same
     sampling sequence, one fresh process per model);
  2. recomputes the LEGACY rows (mech_scores_legacy, CalibratedLegacy /
     SingleStageLegacy) and compares them with the stored Phase 6 rows (the
     reconstruction check: the retrained models must be Phase 6's models);
  3. calibrates with the CORRECTED implementation at 1, 5 and 10%: is it
     feasible, how many validation rows are rejected, and the inner J.

No outer test data are read. Writes ~/tm_scratch/audit/r2/resolve_<ds>.json.
Usage: 81_resolve_ambiguous.py <unsw|cic>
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
DS = sys.argv[1]
if DS == "cic":
    os.environ["TM_FAMILIES"] = "Bot,BruteForce,DDoS,DoS,PortScan,WebAttack"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


n51 = _load("n51", "51_nested_inner.py")
n54 = _load("n54", "54_nested_select.py")
r77 = None
S = Path.home() / "tm_scratch"
OUT = S / "audit" / "r2"
UNK = 99


def ambiguous_cases():
    """{outer: [candidate row identity]} for class-conditional picks of the
    rows-criterion selection with a stored row exactly one row over budget."""
    sel = json.load(open(S / "phase6_budgetfix_rows" / DS / "selection.json"))["selection"]
    rows = {}
    for p in sorted((S / "phase6" / DS).glob("pair_*/results.json")):
        P = json.load(open(p))
        n = P["n_val"]
        for r in P["tm"]:
            e = round(r.get("known_rej", 0) * n) - int(np.floor(r["budget"] * n + 1e-9))
            rows.setdefault((r["outer"], n54.cid(r, "tm")), []).append(e)
    cases = {}
    for s in sel:
        for b in sel[s]:
            for u, c in sel[s][b].items():
                if c.get("infeasible") or c.get("rule") != "classcond":
                    continue
                if 1 in rows[(u, tuple(c["cand"]))]:
                    cases.setdefault(u, {})[tuple(c["cand"])] = c
    return cases


def _job(job):
    """Pool entry point: spawned workers re-run this file's top level, so n51
    is available to them here (a module loaded by path cannot be pickled)."""
    return n51._dispatch(job)


def train_candidate(D, cand, cfg):
    """The candidate's models, trained exactly as 51.train_all trains them."""
    family, st, C, T = cand[0], cand[1], cand[2], cand[3]
    ni = D["ni"]
    X, y = D["resample"](D["X_fit"], D["y_fit"], st)
    fams = sorted(set(np.unique(D["y_fit"]).tolist()) - {ni})
    jobs = []
    if family == "banks":
        rng = np.random.default_rng(n51.SEED)
        Xb, yb = n51.banks.balanced_binary(X, y, [ni], rng, n51.BANK_MAX_POS)
        jobs.append(((("bank", st, 0), "normal"), Xb, yb, cfg, n51.SEED))
        for c in fams:
            Xb, yb = n51.banks.balanced_binary(X, y, [c], rng, n51.BANK_MAX_POS)
            jobs.append(((("bank", st, 0), f"fam{c}"), Xb, yb, cfg, n51.SEED))
    else:
        rng = np.random.default_rng(n51.SEED)
        idx = np.concatenate([rng.choice(np.where(y == c)[0], min(n51.MC_PER_CLASS, int((y == c).sum())),
                                         replace=False) for c in np.unique(y)])
        classes = sorted(np.unique(y).tolist())
        enc = {c: i for i, c in enumerate(classes)}
        jobs.append(("MC", ("mc", st, 0), cfg, X[idx], np.array([enc[c] for c in y[idx]])))
    with mp.get_context("spawn").Pool(n51.N_WORKERS, maxtasksperchild=1) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    if family == "banks":
        ms = {k[1]: m[max(m)] for k, m in res}
        return [ms["normal"]] + [ms[f"fam{c}"] for c in fams], fams
    (k, m), = res
    return m[max(m)], fams


def decide(vs, ps, keys, y_val, fams, ni, arch, rule, legacy):
    rr = "margin" if rule == "relmargin" else rule
    out = []
    if arch == "two_stage":
        r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": list(fams),
             "meta": {"normal_idx": ni, "unknown_label": UNK}}
        cal = (n51.ev.CalibratedLegacy if legacy else n51.ev.CalibratedV2)(r)
    else:
        classes = [ni] + list(fams) if arch == "single_banks" else sorted([ni] + list(fams))
        cal = (n51.ss.SingleStageLegacy if legacy else n51.ss.SingleStageV2)(classes, vs, y_val, UNK)
    for b in n51.BUDGETS:
        thr = cal.calibrate(rr, b)
        feas = thr.get("feasible", True)
        for k, P in zip(keys, ps):
            row = {"budget": b, "outer": k[0], "inner": k[1], "feasible": feas,
                   "kmax": int(np.floor(b * len(vs) + 1e-9))}
            if feas:
                if arch == "two_stage":
                    vp = cal.predict(rr, vs[:, 0], vs[:, 1:], thr)[0]
                    hp = cal.predict(rr, P[:, 0], P[:, 1:], thr)[0]
                else:
                    vp, hp = cal.predict(rr, vs, thr)[0], cal.predict(rr, P, thr)[0]
                row.update(n51.inner_metrics(y_val, vp, hp, fams, ni), rejected=int((vp == UNK).sum()))
            else:
                row.update(min_rejected=thr["min_rejected"])
            out.append(row)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = ambiguous_cases()
    path = OUT / f"resolve_{DS}.json"
    res = json.load(open(path)) if path.exists() else {}
    fam_all = n54.FAMS[DS]
    for u, cands in cases.items():
        for v in fam_all:
            if v == u:
                continue
            a, b = sorted([u, v], key=fam_all.index)
            pair_file = S / "phase6" / DS / f"pair_{a.lower()}__{b.lower()}" / "results.json"
            if not pair_file.exists():
                continue
            stored = json.load(open(pair_file))
            todo = [c for c in cands if f"{u}|{v}|{json.dumps(list(c))}" not in res]
            if not todo:
                continue
            t0 = time.perf_counter()
            D = (n51.unsw_pair if DS == "unsw" else n51.cic_pair)(a, b)
            keys = list(D["X_pu"])
            y_val, ni = D["y_val"], D["ni"]
            for cand in todo:
                c = cands[cand]
                cfg = c["cfg"]
                models, fams = train_candidate(D, cand, cfg)
                arch, mech, rule = cand[4], cand[5], cand[6]
                if cand[0] == "banks":
                    T = models[0]["T"]
                    vv = np.stack([n51.tm_fast.class_votes(m, D["X_val"]) for m in models], 1)
                    vpu = [np.stack([n51.tm_fast.class_votes(m, D["X_pu"][k]) for m in models], 1) for k in keys]
                    own = [y_val == ni] + [y_val == f for f in fams]
                else:
                    T = models["T"]
                    vv = n51.tm_fast.class_votes(models, D["X_val"])
                    vpu = [n51.tm_fast.class_votes(models, D["X_pu"][k]) for k in keys]
                    own = [y_val == f for f in sorted([ni] + fams)]
                leg_vs, leg_ps = n51.mech_scores_legacy(vv, vpu, T, y_val, own)[mech]
                cor_vs, cor_ps = n51.mech_scores(vv, vpu, T, y_val, own)[mech]
                legacy = decide(leg_vs, leg_ps, keys, y_val, fams, ni, arch, rule, True)
                corrected = decide(cor_vs, cor_ps, keys, y_val, fams, ni, arch, rule, False)
                # reconstruction check against the stored Phase 6 rows of this candidate
                st_rows = [r for r in stored["tm"] if n54.cid(r, "tm") == cand]
                diffs = []
                for r in st_rows:
                    m = next(x for x in legacy if x["outer"] == r["outer"] and x["inner"] == r["inner"]
                             and abs(x["budget"] - r["budget"]) < 1e-9)
                    diffs.append(max(abs(m[k] - r[k]) for k in ("J", "known_rej", "pu_recall", "katk_f1")))
                res[f"{u}|{v}|{json.dumps(list(cand))}"] = {
                    "outer": u, "inner": v, "cand": list(cand), "n_val": int(len(y_val)),
                    "reconstruction_max_abs_diff": float(max(diffs)), "n_stored_rows": len(st_rows),
                    "legacy": legacy, "corrected": corrected}
                fz = [x for x in corrected if x["outer"] == u]
                print(f"{u} | {v} {cand[1:]}: reconstruction diff {max(diffs):.2e}; corrected feasible "
                      f"{[ (x['budget'], x['feasible']) for x in fz]}", flush=True)
            json.dump(res, open(path, "w"), indent=1, default=float)
            print(f"  pair {a}-{b} {time.perf_counter() - t0:.0f}s", flush=True)
            del D
    # verdict per (outer, candidate): feasible at every budget in every inner run of its fold
    verdict = {}
    for k, x in res.items():
        if not k.startswith(("_",)):
            key = f"{x['outer']}|{json.dumps(x['cand'])}"
            ok = all(r["feasible"] for r in x["corrected"] if r["outer"] == x["outer"])
            verdict[key] = verdict.get(key, True) and ok
    res["_verdict"] = verdict
    json.dump(res, open(path, "w"), indent=1, default=float)
    print("verdict (feasible in every inner run of the fold):", json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
