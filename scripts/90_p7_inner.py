"""
Phase 7 (final corrected nested LOAFO evaluation), inner loop.

Every unordered pair {a, b} of attack families of a dataset is one inner run
(UNSW-NB15: 36 pairs, CICIDS2017: 15). The model is trained with both a and b
absent, so it serves both nested directions:
  "a>b" = outer family a held out, inner pseudo-unknown family b
  "b>a" = outer family b held out, inner pseudo-unknown family a
No outer test row is read (data built by Phase 6's 51 pair code).

Stages
  prep    builds the pair (diag_common.prep, Phase 6's partitions, windows,
          encoders fitted on fit rows only)
  grid    Phase 6's pre-registered candidate grid, fully corrected:
            TM banks  clauses {100,300,1000,3000} x T/clauses {0.05,0.25}, s=5,
                      sampling {smote, none}, 1 epoch
            TM mc     clauses {300,1000} x T/clauses {0.05,0.25}, s=5,
                      sampling {smote, none}, 1 epoch
            RF, XGBoost  Phase 6 grids, Boolean and continuous features,
                      capped real rows, balanced class weights
          scores clipped / unclipped / zcal / range (+ Platt for banks), all
          fitted on the cal half of known validation rows; architectures
          single_mc, single_banks, two_stage (OpenSATM); rules of
          diag_r2.rules_for; corrected decision code (openset_core): no
          perturbation, deterministic ties, strict floor budgets, infeasible
          calibrations flagged. Rows are stored PER DIRECTION (compact).
  epochs  after 91_p7_select.py: every TM model key selected (first choice
          and fallbacks up to EPOCH_FALLBACKS) for an outer family u is
          retrained on each of u's inner pairs with checkpoints {1, 2, 5, 10}
          (seed 42, same sample) and scored; 91 then picks the epoch.

Validation layout (diag_r2.split_cal): known validation rows are split per
class into cal (thresholds, score transforms) and rep halves; pseudo-unknown
rows into sel and rep halves. Selection uses (cal, sel).

Writes ~/tm_scratch/p7/<ds>/<a>__<b>/{meta,grid,epochs}.json
Usage: 90_p7_inner.py <unsw|cic> <famA> <famB> <prep|grid|epochs>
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
spec = importlib.util.spec_from_file_location("m82", HERE / "82_r2_diagnostics.py")
m82 = importlib.util.module_from_spec(spec)
sys.argv, _argv = sys.argv[:1], sys.argv
spec.loader.exec_module(m82)
sys.argv = _argv
dc, r2 = m82.dc, m82.r2
core = dc.n51().core
assert not core.LEGACY, "TM_LEGACY_DECISIONS must not be set for Phase 7"

P7 = Path(os.environ.get("P7_ROOT", Path.home() / "tm_scratch" / "p7"))
m82.AUD = P7
SEED = 42
EPOCH_CKPTS = [1, 2, 5, 10]
EPOCH_FALLBACKS = 2          # model keys per (system, budget, outer family) retrained in the epochs stage
ARCHS = {"banks": ["two_stage", "single_banks"], "mc": ["single_mc"]}
SMOKE = os.environ.get("P7_SMOKE") == "1"
if SMOKE:
    P7 = P7.parent / "p7_smoke"
    m82.AUD = P7
    EPOCH_CKPTS = [1, 2]
    _n = dc.n51()
    _n.BANK_GRID, _n.MC_GRID = _n.BANK_GRID[:1], _n.MC_GRID[:1]
    _n.RF_GRID, _n.XGB_GRID = _n.RF_GRID[:1], _n.XGB_GRID[:1]
FAMS = {"unsw": ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode",
                 "Worms"],
        "cic": ["Bot", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack"]}
log = m82.log


def pdir(ds, a, b):
    return P7 / ds / f"{a.lower()}__{b.lower()}"


def compact_dir(rows):
    """Per (decision, direction, half, budget) rows, rounded (storage)."""
    out = []
    for r in rows:
        out.append({"mech": r["mech"], "arch": r["arch"], "rule": r["rule"], "dir": r["dir"], "half": r["half"],
                    "budget": r["budget"], "feasible": bool(r["feasible"]),
                    **{k: (None if r.get(k) is None else round(float(r[k]), 6)) for k in r2.KEYS if k in r}})
    return out


def score_tm(Pp, kind, ms):
    rows, sc = Pp.score(kind, ms, archs=ARCHS[kind])
    size = dc.n51().packed_bytes(dc.n51().tm_compact(sc["ms"] if kind == "banks" else [sc["ms"]]))
    return rows, sc, size


def stage_grid(ds, Pp):
    D = Pp.D
    jobs = []
    for st in ("smote", "none"):
        for ci, cfg in enumerate(dc.n51().BANK_GRID):
            cfg = {k: v for k, v in cfg.items() if k != "epochs"}
            jobs += dc.bank_jobs(D, ("bank", st, ci), cfg, SEED, [1], st=st)[0]
        for ci, cfg in enumerate(dc.n51().MC_GRID):
            cfg = {k: v for k, v in cfg.items() if k != "epochs"}
            src, idx = dc.phase6_mc_idx(D, st, SEED)
            jobs += dc.mc_jobs(D, ("mc", st, ci), cfg, SEED, [1], idx, source=src)
    log(f"grid: {len(jobs)} models")
    res = dc.train(jobs)
    log("trained")
    out = {"configs": [], "trees": [], "dirs": D.dirs, "n_pu": D.meta["n_pu"],
           "n_pu_sel": {t: int(len(D.X_pu[t]["sel"])) for t in D.dirs},
           "enc_bool_bytes": D.meta["enc_bool_bytes"]}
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
                rows, sc, size = score_tm(Pp, kind, ms)
                out["configs"].append({"track": kind, "st": st, "ci": ci, "cfg": cfg, "train_s": t,
                                       "size_compact": size, "rows": compact_dir(rows), "sat": sc["sat"]})
                log(f"  {kind} {st} {cfg}: scored")
    m = dc.n51()
    pos_all = np.arange(len(D.cap))
    for rep in ("boolean", "continuous"):
        for kind, grid in (("rf", m.RF_GRID), ("xgb", m.XGB_GRID)):
            for cfg in grid:
                rows, size, fit_s = Pp.tree_fit_eval(kind, rep, cfg, pos_all, SEED, weighted=True)
                out["trees"].append({"model": kind, "repr": rep, "cfg": cfg, "size_compact": size, "fit_s": fit_s,
                                     "rows": compact_dir(rows)})
        log(f"  trees {rep}: done")
    return out


def stage_epochs(ds, Pp, a, b):
    """Retrain the model keys that 91 asks for on this pair with checkpoints."""
    req = json.load(open(P7 / ds / "epoch_requests.json"))
    key = f"{a.lower()}__{b.lower()}"
    keys = req.get(key, [])
    D = Pp.D
    jobs = []
    for k in keys:
        kind, st, cfg = k["track"], k["st"], k["cfg"]
        tag = (kind, st, json.dumps(cfg, sort_keys=True))
        if kind == "banks":
            jobs += dc.bank_jobs(D, tag, cfg, SEED, EPOCH_CKPTS, st=st)[0]
        else:
            src, idx = dc.phase6_mc_idx(D, st, SEED)
            jobs += dc.mc_jobs(D, tag, cfg, SEED, EPOCH_CKPTS, idx, source=src)
    log(f"epochs: {len(keys)} model keys, {len(jobs)} training jobs, checkpoints {EPOCH_CKPTS}")
    res = dc.train(jobs) if jobs else {}
    out = {"checkpoints": EPOCH_CKPTS, "models": []}
    for k in keys:
        kind, st, cfg = k["track"], k["st"], k["cfg"]
        tag = (kind, st, json.dumps(cfg, sort_keys=True))
        per = []
        for ep in EPOCH_CKPTS:
            if kind == "banks":
                ms = {kk[1]: v["models"][ep] for kk, v in res.items() if kk[0] == tag}
                t = sum(v["time"][ep] for kk, v in res.items() if kk[0] == tag)
            else:
                ms = res[(tag, "mc")]["models"][ep]
                t = res[(tag, "mc")]["time"][ep]
            rows, sc, size = score_tm(Pp, kind, ms)
            per.append({"epoch": ep, "train_s": t, "size_compact": size, "rows": compact_dir(rows),
                        "sat": sc["sat"]})
            log(f"  {kind} {st} {cfg} epoch {ep}: scored")
        out["models"].append({"track": kind, "st": st, "cfg": cfg, "per_epoch": per})
    return out


def main():
    ds, a, b, stage = sys.argv[1:5]
    d = pdir(ds, a, b)
    if stage == "prep":
        d.mkdir(parents=True, exist_ok=True)
        meta = dc.prep(ds, (a, b), d)
        log(json.dumps({k: v for k, v in meta.items() if k != "names"}))
        return
    m82.pdir = pdir
    Pp = m82.Pair(ds, a, b)
    t0 = time.perf_counter()
    out = stage_grid(ds, Pp) if stage == "grid" else stage_epochs(ds, Pp, a, b)
    out["elapsed_s"] = time.perf_counter() - t0
    out["pair"] = [a, b]
    json.dump(out, open(d / f"{stage}.json", "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    log(f"wrote {d / (stage + '.json')} in {out['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
