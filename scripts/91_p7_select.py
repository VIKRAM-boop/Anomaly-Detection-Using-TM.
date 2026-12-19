"""
Phase 7: nested selection from inner results only (no outer row is read).

Systems (principal comparison):
  TM_mc_single        multi-class TM, single-stage
  TM_banks_single     TM banks, single-stage
  OpenSATM_two_stage  TM banks, Normal gate then family stage
  RF_boolean, XGB_boolean, RF_continuous, XGB_continuous

A candidate is (trained model key, decision = score mechanism / architecture /
rule[, epoch]). For outer family u, its score is the mean over u's eligible
inner families v (>= 30 pseudo-unknown rows in direction u>v) of J =
harmonic mean(pseudo-unknown recall, known-attack macro F1), selection half
(cal known rows, sel pseudo-unknown rows), 5% budget. Exclusions:
  - a calibration infeasible at ANY budget (1/5/10%) in ANY of u's inner
    runs (revision 3: never silently dropped later; see 92 for the outer
    fallback);
  - pipeline size: encoder + compact model + rejection state (54's
    rejection_bytes), the LARGEST over u's inner runs, above the size budget.
Ranking: highest J; within 0.005 of the best, the smallest pipeline; the
rule applied repeatedly gives a fixed fallback order (as Phase 6, 54).

Two passes
  grid   (after 90 grid)   epoch 1 candidates -> selection_grid.json and
         epoch_requests.json: for every TM system, size budget and outer u,
         the first EPOCH_FALLBACKS distinct model keys of the ranked list,
         to be retrained with checkpoints on u's inner pairs (90 epochs).
  final  (after 90 epochs) the retrained keys enter with every checkpoint.
         Epoch rule (A13): for each (model key, decision), the smallest
         checkpoint whose J is within 0.005 of that candidate's best J over
         the checkpoints whose size fits the budget. The other grid
         candidates (epoch 1) follow in the fallback order. -> selection.json

Usage: 91_p7_select.py <unsw|cic> <grid|final>
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("s54", HERE / "54_nested_select.py")
s54 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s54)

P7 = Path(os.environ.get("P7_ROOT", Path.home() / "tm_scratch" / "p7"))
if os.environ.get("P7_SMOKE") == "1":
    P7 = P7.parent / "p7_smoke"
P6 = HERE.parent / "results" / "phase6"
BUDGETS = s54.BUDGETS
MIN_PU, SEL, TIE, RANK_KEEP = 30, 0.05, 0.005, 30
EPOCH_FALLBACKS = 2
FAMS = s54.FAMS
SYSTEMS = {"TM_mc_single": ("mc", "single_mc"), "TM_banks_single": ("banks", "single_banks"),
           "OpenSATM_two_stage": ("banks", "two_stage"),
           "RF_boolean": ("rf", "boolean"), "XGB_boolean": ("xgb", "boolean"),
           "RF_continuous": ("rf", "continuous"), "XGB_continuous": ("xgb", "continuous")}
TM_SYSTEMS = ["TM_mc_single", "TM_banks_single", "OpenSATM_two_stage"]


def pairs(ds):
    out = []
    for d in sorted((P7 / ds).glob("*__*")):
        if (d / "grid.json").exists():
            g = json.load(open(d / "grid.json"))
            p6 = P6 / ds / f"pair_{d.name}" / "results.json"
            enc_c = json.load(open(p6))["sizes"]["enc_cont"] if p6.exists() else None
            ep = json.load(open(d / "epochs.json")) if (d / "epochs.json").exists() else None
            out.append({"name": d.name, "grid": g, "enc_cont": enc_c, "epochs": ep})
    return out


def dkey(r):
    return (r["mech"], r["arch"], r["rule"])


def index_rows(rows):
    """-> {decision: {"J": {dir: J at 5% sel}, "feasible": bool (all budgets, dirs, halves),
                      "pu_recall": {dir}, "katk_f1": {dir}}}"""
    out = {}
    for r in rows:
        e = out.setdefault(dkey(r), {"J": {}, "pu_recall": {}, "katk_f1": {}, "feasible": True})
        if not r["feasible"]:
            e["feasible"] = False
        if r["half"] == "sel" and abs(r["budget"] - SEL) < 1e-9 and r["feasible"]:
            e["J"][r["dir"]] = r["J"]
            e["pu_recall"][r["dir"]] = r["pu_recall"]
            e["katk_f1"][r["dir"]] = r["katk_f1"]
    return out


def tm_key(track, st, cfg):
    return (track, st, json.dumps(cfg, sort_keys=True))


def collect(ds, P, use_epochs):
    """-> {(system, u): {cand_id: {"J": {v: J}, "size": [..], "feasible": bool, "info": {...}}}}"""
    n_cls = len(FAMS[ds])
    table = {}
    for p in P:
        g = p["grid"]
        eb = g["enc_bool_bytes"]
        dirs = [t for t in g["dirs"] if g["n_pu"][t] >= MIN_PU]
        sources = []
        for c in g["configs"]:
            sources.append(("tm", tm_key(c["track"], c["st"], c["cfg"]), 1, c["size_compact"], c["rows"],
                            {"track": c["track"], "st": c["st"], "cfg": c["cfg"], "epoch": 1,
                             "train_s": c["train_s"]}))
        if use_epochs and p["epochs"]:
            for m in p["epochs"]["models"]:
                for pe in m["per_epoch"]:
                    sources.append(("tm", tm_key(m["track"], m["st"], m["cfg"]), pe["epoch"], pe["size_compact"],
                                    pe["rows"], {"track": m["track"], "st": m["st"], "cfg": m["cfg"],
                                                 "epoch": pe["epoch"], "train_s": pe["train_s"],
                                                 "retrained": True}))
        for t in g["trees"]:
            sources.append(("tree", (t["model"], t["repr"], json.dumps(t["cfg"], sort_keys=True)), None,
                            t["size_compact"], t["rows"], {"model": t["model"], "repr": t["repr"], "cfg": t["cfg"],
                                                           "fit_s": t["fit_s"]}))
        for kind, mk, ep, msize, rows, info in sources:
            if kind == "tm" and info.get("retrained") is None and use_epochs and p["epochs"] and \
                    any(tm_key(m["track"], m["st"], m["cfg"]) == mk for m in p["epochs"]["models"]):
                continue          # the retrained run's epoch-1 checkpoint replaces the grid entry
            for dec, e in index_rows(rows).items():
                if kind == "tm":
                    track = info["track"]
                    systems = [s for s in TM_SYSTEMS if SYSTEMS[s] == (track, dec[1])]
                    size = eb + msize + s54.rejection_bytes("tm", dec[1], dec[0], dec[2], n_cls)
                else:
                    systems = [s for s in SYSTEMS if SYSTEMS[s] == (info["model"], info["repr"])]
                    enc = eb if info["repr"] == "boolean" else (p["enc_cont"] or eb)
                    size = enc + msize + s54.rejection_bytes("tree", None, None, dec[2], n_cls)
                for t in dirs:
                    u, v = t.split(">")
                    for s in systems:
                        cid = json.dumps([list(mk), ep, list(dec)])
                        x = table.setdefault((s, u), {}).setdefault(cid, {
                            "J": {}, "pu_recall": {}, "katk_f1": {}, "size": {}, "feasible": True,
                            "info": {**info, "decision": list(dec), "model_key": list(mk)}})
                        if not e["feasible"]:
                            x["feasible"] = False
                        if t in e["J"]:
                            x["J"][v], x["pu_recall"][v], x["katk_f1"][v] = e["J"][t], e["pu_recall"][t], e["katk_f1"][t]
                        x["size"][v] = size
    return table


def rank(scored):
    rest, out = list(scored), []
    while rest and len(out) < RANK_KEEP:
        best = max(s["J"] for s in rest)
        near = [s for s in rest if s["J"] >= best - TIE]
        pick = min(near, key=lambda s: (s["size_max"], s["cid"]))
        out.append(pick)
        rest.remove(pick)
    return out


def score_all(cands, need):
    out = []
    for cid, x in cands.items():
        if not x["feasible"] or set(x["J"]) != need or set(x["size"]) != need:
            continue
        out.append({"cid": cid, "J": float(np.mean([x["J"][v] for v in sorted(need)])),
                    "pu_recall": float(np.mean([x["pu_recall"][v] for v in sorted(need)])),
                    "katk_f1": float(np.mean([x["katk_f1"][v] for v in sorted(need)])),
                    "J_by_inner": x["J"], "size_max": float(max(x["size"].values())), **x["info"]})
    return out


def epoch_rule(scored, cap):
    """A13: per (model key, decision) keep the smallest checkpoint within TIE of
    its best checkpoint (among checkpoints whose size fits); candidates
    without checkpoints (epoch 1 grid entries, trees) pass through."""
    groups = {}
    for s in scored:
        if cap is not None and s["size_max"] > cap:
            continue
        groups.setdefault((json.dumps(s["model_key"]), json.dumps(s["decision"])), []).append(s)
    out = []
    for g in groups.values():
        if len(g) == 1:
            out.append(g[0])
            continue
        top = max(s["J"] for s in g)
        pick = min((s for s in g if s["J"] >= top - TIE), key=lambda s: s["epoch"])
        out.append({**pick, "epoch_curve": {s["epoch"]: s["J"] for s in sorted(g, key=lambda s: s["epoch"])},
                    "epoch_rule": f"smallest checkpoint within {TIE} of the best J over the checkpoints"})
    return out


def main():
    ds, mode = sys.argv[1], sys.argv[2]
    P = pairs(ds)
    table = collect(ds, P, use_epochs=(mode == "final"))
    selection, requests, counts = {}, {}, {}
    for (system, u), cands in sorted(table.items()):
        need = set.union(*[set(x["J"]) | set(x["size"]) for x in cands.values()])
        scored = score_all(cands, need)
        counts[f"{system}|{u}"] = {"candidates": len(cands), "eligible": len(scored),
                                   "excluded_infeasible": sum(not x["feasible"] for x in cands.values()),
                                   "inner": sorted(need)}
        for bname, cap in BUDGETS.items():
            pool = epoch_rule(scored, cap) if mode == "final" else \
                [s for s in scored if cap is None or s["size_max"] <= cap]
            if not pool:
                selection.setdefault(system, {}).setdefault(bname, {})[u] = {
                    "infeasible": True, "budget_bytes": cap,
                    "smallest_candidate_bytes": min((s["size_max"] for s in scored), default=None)}
                continue
            if mode == "final":
                # retrained keys first (they carry the epoch choice), then the epoch-1 grid candidates
                ranked = rank([s for s in pool if s.get("retrained")]) + \
                    rank([s for s in pool if not s.get("retrained")])
            else:
                ranked = rank(pool)
            selection.setdefault(system, {}).setdefault(bname, {})[u] = {
                **ranked[0], "n_candidates": len(pool), "inner": sorted(need), "fallback": ranked[1:RANK_KEEP]}
            if mode == "grid" and system in TM_SYSTEMS:
                keys = []
                for s in ranked:
                    k = (s["track"], s["st"], json.dumps(s["cfg"], sort_keys=True))
                    if k not in keys:
                        keys.append(k)
                    if len(keys) == EPOCH_FALLBACKS:
                        break
                for v in need:
                    a, b = sorted([u, v], key=lambda f: FAMS[ds].index(f))
                    pr = f"{a.lower()}__{b.lower()}"
                    lst = requests.setdefault(pr, [])
                    for k in keys:
                        e = {"track": k[0], "st": k[1], "cfg": json.loads(k[2])}
                        if e not in lst:
                            lst.append(e)
    name = "selection_grid.json" if mode == "grid" else "selection.json"
    json.dump({"dataset": ds, "mode": mode, "budgets_bytes": BUDGETS, "selection": selection, "counts": counts,
               "n_pairs": len(P)}, open(P7 / ds / name, "w"), indent=1, default=float)
    if mode == "grid":
        json.dump(requests, open(P7 / ds / "epoch_requests.json", "w"), indent=1)
        n = sum(len(v) for v in requests.values())
        print(f"{ds}: {len(P)} pairs, epoch requests: {n} model keys over {len(requests)} pairs")
    for system, by_b in selection.items():
        for bname, by_u in by_b.items():
            for u, s in by_u.items():
                if s.get("infeasible"):
                    print(f"{system:20s} {bname:12s} {u:15s} INFEASIBLE")
                else:
                    print(f"{system:20s} {bname:12s} {u:15s} J={s['J']:.3f} size {s['size_max'] / 1024:7.1f} KB "
                          f"ep {s.get('epoch')} {s['decision']} {s.get('st', s.get('repr'))} {s['cfg']}")


if __name__ == "__main__":
    main()
