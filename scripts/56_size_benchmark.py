"""
Phase 6, Task 3 (revised 2026-12): inference cost of the budget-selected
pipelines, model-only and end-to-end.

For each dataset, several outer folds and seeds, every distinct
configuration that 55 accepted under a size budget (strict budgets, after
any fallback) is retrained with its selection recipe and measured in FRESH
processes on one thread (OMP/OpenBLAS/MKL/vecLib threads = 1, n_jobs = 1):

  model-only   input = the already-encoded rows; scores + score transform
               (clip / zcal) + open-set rejection decision
  end-to-end   input = the raw per-flow record with its window features
               (a pandas frame for UNSW-NB15, the numeric vector and
               protocol for CICIDS2017); encoder transform + the above.
               Window-feature computation (per-host state over past flows)
               is upstream of the model and is not included.

Each process: load, 3 warm-up batches, then 7 timed batches of 10,000 rows
(throughput = median rows/s; IQR reported); 50 warm-up single rows, then
3 x 1,000 timed single-row calls (latency median and p95 over all 3,000);
peak inference memory = peak RSS (ru_maxrss) over all inference minus the
RSS once the model and inputs are loaded and before any inference; RSS
after load and peak RSS are reported too. The same procedure, batch size, thread count
and machine are used for every model.

Thresholds are set at the 5% budget on validation with the rule's own
form (global / class-conditional / margin, gate for two-stage); they only
fix the work done, not reported detection.

The TM is evaluated by tm_fast's NumPy clause evaluation (every clause on
every row), not a bit-parallel kernel: these numbers measure this
framework's implementation, not the best a Tsetlin machine can do.

Writes ~/tm_scratch/phase6/<ds>/benchmark_v2.json.

Usage: 56_size_benchmark.py <unsw|cic> [--folds=A,B] [--seeds=42,1234]
"""
import importlib.util
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BATCH = 10000
N_WARM_BATCH, N_REP_BATCH = 3, 7
N_WARM_SINGLE, N_SINGLE, N_SINGLE_REP = 50, 1000, 3
DEFAULT_FOLDS = {"unsw": ["DoS", "Fuzzers", "Reconnaissance"], "cic": ["DoS", "PortScan"]}
DEFAULT_SEEDS = [42, 1234]

# ---------------- child: one measurement in a fresh process ----------------

def child(path, mode):
    import resource
    t0 = time.perf_counter()
    obj = pickle.load(open(path, "rb"))
    sys.path.insert(0, str(HERE))
    import tm_fast
    import phase6_encoders as penc
    st, ds = obj["encoder"], obj["ds"]
    def encode(raw, which):
        if ds == "unsw":
            return penc.unsw_transform(st, raw) if which == "boolean" else penc.unsw_cont_transform(st, raw)
        Xn, pr = raw
        return penc.cic_transform(st, Xn, pr) if which == "boolean" else penc.cic_cont_transform(st, Xn, pr)
    def decide(s, thr, arch, rule):
        """s: (n, K) scores; column 0 = Normal gate for two-stage."""
        if arch == "two_stage":
            gate_attack = s[:, 0] < thr["gate"]
            f = s[:, 1:]
        else:
            gate_attack, f = None, s
        o = np.argsort(-f, 1)
        top = np.take_along_axis(f, o[:, :1], 1)[:, 0]
        if rule == "margin":
            stat = top - np.take_along_axis(f, o[:, 1:2], 1)[:, 0]
            rej = stat < thr["theta"]
        elif rule == "classcond":
            rej = top < thr["theta_c"][o[:, 0]]
        else:
            rej = top < thr["theta"]
        pred = np.where(rej, -1, o[:, 0])
        return pred if gate_attack is None else np.where(gate_attack, pred, -2)
    if obj["kind"] == "tm":
        models, T, mech, arch, rule, thr = (obj[k] for k in ("models", "T", "mech", "arch", "rule", "thr"))
        def model_infer(x):
            if arch == "single_mc":
                s = tm_fast.class_votes(models[0], x).astype(np.float64)
                if mech == "clipped":
                    s = np.clip(s, -T, T)
            else:
                v = np.stack([tm_fast.class_votes(m, x) for m in models], 1)
                if mech == "clipped":
                    v = np.clip(v, -T, T)
                s = (v[..., 1] - v[..., 0]).astype(np.float64)
            if mech == "zcal":
                s = (s - thr["mu"]) / thr["sd"]
            return decide(s, thr, arch, rule)
        which = "boolean"
    else:
        m, rule, thr = obj["model"], obj["rule"], obj["thr"]
        def model_infer(x):
            p = m.predict_proba(x)
            return decide(p, thr, "single", rule)
        which = obj["repr"]
    X = obj["X"] if mode == "model" else None
    raw = obj["raw"] if mode == "e2e" else None
    del obj
    import gc
    gc.collect()
    rss_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss    # model + inputs loaded, no inference yet
    def batch(i0, n):
        if mode == "model":
            return model_infer(X[i0:i0 + n])
        r = raw.iloc[i0:i0 + n] if ds == "unsw" else (raw[0][i0:i0 + n], raw[1][i0:i0 + n])
        return model_infer(encode(r, which))
    for _ in range(N_WARM_BATCH):
        batch(0, BATCH)
    for i in range(N_WARM_SINGLE):
        batch(i, 1)
    rates = []
    for _ in range(N_REP_BATCH):
        t = time.perf_counter()
        batch(0, BATCH)
        rates.append(BATCH / (time.perf_counter() - t))
    lat = []
    for _ in range(N_SINGLE_REP):
        for i in range(N_SINGLE):
            t = time.perf_counter()
            batch(i, 1)
            lat.append(time.perf_counter() - t)
    lat = np.array(lat) * 1e6
    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    q1, q3 = np.percentile(rates, [25, 75])
    # macOS reports ru_maxrss in bytes
    print(json.dumps({"rows_per_s": float(np.median(rates)), "rows_per_s_iqr": [float(q1), float(q3)],
                      "latency_us_median": float(np.median(lat)), "latency_us_p95": float(np.percentile(lat, 95)),
                      "rss_after_load_MB": rss_loaded / 2**20,
                      "peak_rss_MB": rss_peak / 2**20,
                      "peak_inference_extra_MB": (rss_peak - rss_loaded) / 2**20,
                      "total_s": time.perf_counter() - t0}))

# ---------------- parent ----------------

def load55(ds):
    """Load 55 as module 'o55' and register it at import time, so that the
    spawn workers of o55.train_tm (which re-import this file) can unpickle
    o55._dispatch."""
    saved, sys.argv = sys.argv, ["55", ds]
    spec = importlib.util.spec_from_file_location("o55", HERE / "55_outer_refit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["o55"] = mod
    spec.loader.exec_module(mod)
    sys.argv = saved
    return mod

def bench_ds():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    return a[0] if a else None

if "--child" not in sys.argv and bench_ds() in ("unsw", "cic"):
    O55 = load55(bench_ds())

def hardware():
    def sc(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except Exception:
            return None
    import sklearn
    import xgboost
    return {"machine": platform.machine(), "os": platform.platform(), "cpu": sc("machdep.cpu.brand_string"),
            "logical_cpus": os.cpu_count(), "memory_bytes": sc("hw.memsize"), "python": platform.python_version(),
            "numpy": np.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
            "threads": 1, "batch_rows": BATCH}

def thresholds(arch, rule, sv, b=0.05):
    """5%-budget thresholds of the rule's form on validation scores."""
    thr = {}
    f = sv
    if arch == "two_stage":
        thr["gate"] = float(np.quantile(sv[:, 0], 0.99))
        f = sv[:, 1:]
    o = np.sort(f, 1)
    top = o[:, -1]
    thr["theta"] = float(np.quantile(top - o[:, -2] if rule == "margin" else top, b))
    am = f.argmax(1)
    thr["theta_c"] = np.array([np.quantile(top[am == k], b) if (am == k).sum() else -np.inf
                               for k in range(f.shape[1])])
    return thr

def main():
    o55 = O55
    ds = bench_ds()
    args = dict(x.split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
    folds = args.get("--folds", ",".join(DEFAULT_FOLDS[ds])).split(",")
    seeds = [int(x) for x in args.get("--seeds", ",".join(map(str, DEFAULT_SEEDS))).split(",")]
    n51 = o55.n51
    s54 = o55._load("s54", "54_nested_select.py")
    import tm_fast
    root = Path(os.environ.get("BENCH_ROOT", o55.ROOT))      # override only for testing
    outcomes = json.load(open(root / "outer_budget_enforcement.json"))
    out_path = root / "benchmark_v2.json"
    out = json.load(open(out_path)) if out_path.exists() else {"hardware": hardware(), "runs": {}}
    n_cls = len(o55.n51_fams())
    tmp = Path(tempfile.mkdtemp())
    for u in folds:
        st_enc, info, raw = o55.outer_encoder(u, keep_test_rows=BATCH + 50)
        todo = {}                      # distinct accepted configurations for this fold
        for key, o in outcomes[u].items():
            if key.startswith("_") or o.get("status") != "ok":
                continue
            system, bname = key.split("|")
            c = o["chosen"]
            todo.setdefault(o55.ckey(u, c, 0), {"c": c, "uses": []})["uses"].append([system, bname])
        for seed in seeds:
            o55.SEEDS = [seed]
            D, Dtree = {}, {}
            for cid, t in todo.items():
                rkey = f"{u}|{seed}|{cid}"
                if rkey in out["runs"]:
                    continue
                c = t["c"]
                if "arch" in c:
                    k = o55.mkey(c)
                    trained, Dd = o55.train_tm(u, [k])
                    D.update(Dd)
                    model, order = trained[(k, seed)]
                    ms = [model] if c["family"] == "mc" else [model[n] for n in order]
                    T = ms[0]["T"]
                    Dst = D[c["resampling"]]
                    if c["arch"] == "single_mc":
                        sv = tm_fast.class_votes(ms[0], Dst["X_val"]).astype(np.float64)
                        if c["mech"] == "clipped":
                            sv = np.clip(sv, -T, T)
                    else:
                        v = np.stack([tm_fast.class_votes(m, Dst["X_val"]) for m in ms], 1)
                        if c["mech"] == "clipped":
                            v = np.clip(v, -T, T)
                        sv = (v[..., 1] - v[..., 0]).astype(np.float64)
                    mu, sd = sv.mean(0), sv.std(0) + 1e-9
                    if c["mech"] == "zcal":
                        sv = (sv - mu) / sd
                    thr = {**thresholds(c["arch"], c["rule"], sv), "mu": mu, "sd": sd}
                    obj = {"kind": "tm", "models": ms, "T": T, "mech": c["mech"], "arch": c["arch"],
                           "rule": c["rule"], "thr": thr}
                    X = Dst["X_test"][:BATCH + 50]
                    which = "boolean"
                    mbytes = n51.packed_bytes(n51.tm_compact(ms))
                    rej = s54.rejection_bytes("tm", c["arch"], c["mech"], c["rule"], n_cls)
                else:
                    (m, classes), mbytes, _ = o55.tree_fit(u, c, seed, Dtree)
                    m.set_params(n_jobs=1)
                    Xf, yf, Xv, yv, Xt, yt = Dtree[c["repr"]]
                    thr = thresholds("single", c["rule"], m.predict_proba(Xv))
                    obj = {"kind": "tree", "model": m, "rule": c["rule"], "thr": thr, "repr": c["repr"]}
                    X = Xt[:BATCH + 50]
                    which = c["repr"]
                    rej = s54.rejection_bytes("tree", None, None, c["rule"], n_cls)
                enc_b = info["enc_bool"] if which == "boolean" else info["enc_cont"]
                obj.update(encoder=st_enc, ds=ds, X=np.ascontiguousarray(X), raw=raw)
                p = tmp / "m.pkl"
                pickle.dump(obj, open(p, "wb"))
                env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "VECLIB_MAXIMUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
                res = {}
                for mode in ("model", "e2e"):
                    r = subprocess.run([sys.executable, __file__, "--child", str(p), mode], capture_output=True,
                                       text=True, env=env)
                    try:
                        res[mode] = json.loads(r.stdout.strip().splitlines()[-1])
                    except Exception:
                        res[mode] = {"error": r.stderr[-2000:]}
                out["runs"][rkey] = {"dataset": ds, "fold": u, "seed": seed, "used_by": t["uses"],
                                     "config": {k_: c[k_] for k_ in c if k_ not in ("inner", "fallback")},
                                     "representation": which, "encoder_bytes": enc_b, "model_bytes": mbytes,
                                     "rejection_bytes": rej, "pipeline_bytes": enc_b + mbytes + rej, **res}
                print(u, seed, t["uses"][0], round((enc_b + mbytes + rej) / 1024), "KB",
                      {m_: (round(v.get("rows_per_s", 0)), round(v.get("latency_us_median", 0)))
                       for m_, v in res.items()}, flush=True)
                json.dump(out, open(out_path, "w"), indent=1, default=float)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
