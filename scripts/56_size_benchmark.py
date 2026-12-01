"""
Phase 6, Task 3: inference cost of the size-budget winners.

For one outer fold (UNSW-NB15, DoS held out; seed 42) every system's
selected configuration under every size budget is trained with its
selection recipe, serialised, and measured in a FRESH process at one thread
(OMP/OpenBLAS/MKL threads = 1, n_jobs = 1):

  throughput   rows/s scoring 50,000 encoded test rows in one batch
               (model scores + the open-set decision)
  latency      median and 95th percentile of 1,000 single-row calls
  memory       peak RSS increase over the process after imports and model
               load (resource.getrusage ru_maxrss), i.e. inference working
               memory, and the RSS after load (model in memory)

Encoding is excluded here (Phase 5, Task 3 timed it separately and it is the
same for every model on the same input). Sizes are the compact serialised
pipeline of PHASE6_PROTOCOL.md.

Writes ~/tm_scratch/phase6/unsw/benchmark.json.

Usage: 56_size_benchmark.py [fold]
"""
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_BATCH = 50000
N_SINGLE = 1000

def child(path, Xpath):
    import resource
    t0 = time.perf_counter()
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    obj = pickle.load(open(path, "rb"))
    X = np.load(Xpath)
    sys.path.insert(0, str(HERE))
    import tm_fast
    if obj["kind"] == "tm":
        models, T, mech, thr = obj["models"], obj["T"], obj["mech"], obj["thr"]
        def infer(x):
            if obj["arch"] == "single_mc":
                s = tm_fast.class_votes(models[0], x).astype(np.float64)
            else:
                v = np.stack([tm_fast.class_votes(m, x) for m in models], 1)
                if mech == "clipped":
                    v = np.clip(v, -T, T)
                s = (v[..., 1] - v[..., 0]).astype(np.float64)
            if mech == "clipped" and obj["arch"] == "single_mc":
                s = np.clip(s, -T, T)
            if mech == "zcal":
                s = (s - thr["mu"]) / thr["sd"]
            top = s.max(1)
            if obj["arch"] == "two_stage":
                gated = s[:, 0] < thr["tau_b"]
                f = s[:, 1:]
                best = f.argmax(1)
                return np.where(gated, np.where(f.max(1) < thr["theta"], -1, best), -2)
            return np.where(top < thr["theta"], -1, s.argmax(1))
    else:
        m = obj["model"]
        def infer(x):
            p = m.predict_proba(x)
            return np.where(p.max(1) < obj["thr"]["theta"], -1, p.argmax(1))
    infer(X[:10])
    rss_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.perf_counter()
    infer(X[:N_BATCH])
    thr_s = N_BATCH / (time.perf_counter() - t)
    rss_batch = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    lat = []
    for i in range(N_SINGLE):
        t = time.perf_counter()
        infer(X[i:i + 1])
        lat.append(time.perf_counter() - t)
    lat = np.array(lat) * 1e6
    # macOS reports ru_maxrss in bytes
    print(json.dumps({"rows_per_s": thr_s, "latency_us_median": float(np.median(lat)),
                      "latency_us_p95": float(np.percentile(lat, 95)),
                      "rss_after_load_MB": rss_loaded / 2**20, "peak_inference_extra_MB": (rss_batch - rss_loaded) / 2**20,
                      "load_s": time.perf_counter() - t0}))

def load55():
    """Load 55 as module 'o55' and register it, at import time, so that the
    spawn workers of o55.train_tm (which re-import this file) can unpickle
    o55._dispatch."""
    os.environ["TM_DATA_DIR"] = str(Path.home() / "tm_scratch" / "data_v2")
    saved, sys.argv = sys.argv, ["55", "unsw"]
    spec = importlib.util.spec_from_file_location("o55", HERE / "55_outer_refit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["o55"] = mod
    spec.loader.exec_module(mod)
    sys.argv = saved
    return mod

if "--child" not in sys.argv:
    O55 = load55()

def main():
    fold = sys.argv[1] if len(sys.argv) > 1 else "DoS"
    o55 = O55
    n51, t2 = o55.n51, o55.t2
    import tm_fast
    sel = json.load(open(o55.ROOT / "selection.json"))["selection"]
    seed = 42
    out = {}
    tmp = Path(tempfile.mkdtemp())
    D = {}
    for system, by_b in sel.items():
        for bname, by_u in by_b.items():
            s = by_u.get(fold)
            if s is None:
                continue
            key = json.dumps([system, bname])
            if "arch" in s:
                k = o55.mkey(s)
                trained, Dd = o55.train_tm(fold, [k])
                st = s["resampling"]
                Dst = Dd[st]
                model, order = trained[(k, seed)]
                ms = [model] if s["family"] == "mc" else [model[n] for n in order]
                T = ms[0]["T"]
                # thresholds at 5% (global rule shape; enough for timing)
                if s["arch"] == "single_mc":
                    sv = tm_fast.class_votes(ms[0], Dst["X_val"]).astype(np.float64)
                else:
                    v = np.stack([tm_fast.class_votes(m, Dst["X_val"]) for m in ms], 1)
                    sv = (v[..., 1] - v[..., 0]).astype(np.float64)
                thr = {"theta": float(np.quantile(sv.max(1), 0.05)), "tau_b": float(np.quantile(sv[:, 0], 0.99)),
                       "mu": sv.mean(0), "sd": sv.std(0) + 1e-9}
                obj = {"kind": "tm", "models": ms, "T": T, "mech": s["mech"], "arch": s["arch"], "thr": thr}
                Xt = Dst["X_test"][:N_BATCH]
                size = n51.packed_bytes(n51.tm_compact(ms))
            else:
                from sklearn.ensemble import RandomForestClassifier
                from xgboost import XGBClassifier
                if s["repr"] not in D:
                    D[s["repr"]] = o55.tree_data(fold, s["repr"])
                Xf, yf, Xv, yv, Xt_all, yt = D[s["repr"]]
                classes = sorted(np.unique(yf).tolist())
                if s["model"] == "rf":
                    m = RandomForestClassifier(random_state=seed, n_jobs=8, **s["cfg"]).fit(Xf, yf)
                    size = n51.packed_bytes(n51.rf_compact(m))
                    m.set_params(n_jobs=1)
                else:
                    enc = {c: i for i, c in enumerate(classes)}
                    ye = np.array([enc[c] for c in yf])
                    w = len(ye) / (len(classes) * np.bincount(ye))
                    m = XGBClassifier(random_state=seed, n_jobs=8, tree_method="hist", **s["cfg"]).fit(
                        Xf, ye, sample_weight=w[ye])
                    size = n51.packed_bytes(n51.xgb_compact(m))
                    m.set_params(n_jobs=1)
                pv = m.predict_proba(Xv)
                obj = {"kind": "tree", "model": m, "thr": {"theta": float(np.quantile(pv.max(1), 0.05))}}
                Xt = Xt_all[:N_BATCH]
            p = tmp / "m.pkl"
            pickle.dump(obj, open(p, "wb"))
            xp = tmp / "X.npy"
            np.save(xp, np.ascontiguousarray(Xt).astype(np.float32))
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "VECLIB_MAXIMUM_THREADS": "1"}
            r = subprocess.run([sys.executable, __file__, "--child", str(p), str(xp)], capture_output=True,
                               text=True, env=env)
            try:
                res = json.loads(r.stdout.strip().splitlines()[-1])
            except Exception:
                res = {"error": r.stderr[-2000:]}
            out[key] = {"system": system, "budget": bname, "model_size_compact": size,
                        "config": {k: s[k] for k in s if k not in ("inner",)}, **res}
            print(system, bname, round(size / 1024), "KB", res, flush=True)
            json.dump(out, open(o55.ROOT / "benchmark.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
