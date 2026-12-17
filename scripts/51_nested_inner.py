"""
Phase 6, Tasks 1 and 3: the INNER loop of fully nested open-set selection.

For outer held-out family u, nothing about u may influence any choice. For
each inner pseudo-unknown family v != u, a model is trained with BOTH u and
v absent, calibrated on known validation rows, and scored on v's
validation-period rows. A model trained without {u, v} is the same model
whether u or v is the outer family, so one run per UNORDERED pair {a, b}
serves both directions:

  direction (outer a, inner b): pseudo-unknowns = b's validation-period rows
  direction (outer b, inner a): pseudo-unknowns = a's validation-period rows

Neither direction touches outer test data. Per pair:

  partitions  all rows of a and b removed; the fit/validation split is
              recomputed on the remaining known rows (UNSW-NB15: the last
              10% of the training period by time, as 09; CICIDS2017: 40's
              per-class 72/8 split of the training partitions; test-
              partition rows are never loaded or windowed).
  windows     known rows: medium (10 s) windows, completed flows only (00b),
              over traffic with every a and b flow removed. Pseudo-unknown
              rows of v (outer u): windows over traffic with every u flow
              and v's fit-period flows removed, so v's own validation-period
              traffic is there, as a new attack's is in deployment.
              CICIDS2017 only: test-partition flows of every class are also
              removed before windowing (the per-class split interleaves
              partitions in time; see PHASE6_PROTOCOL.md).
  encoding    09's (UNSW) / 40's (CICIDS) literals, fitted on fit rows only;
              continuous inputs for the trees as 20 / 40 build them.
  validation  every known attack row plus at most 50,000 Normal rows (fixed
              seed), for calibration and the known-class metrics.
  training    seed 42; family banks on balanced samples of at most 10,000
              positives; multi-class TM on at most 10,000 rows per class;
              trees on the capped real rows (09's "none" rows).

Candidates (pre-registered in PHASE6_PROTOCOL.md):

  TM banks  clauses {100, 300, 1000, 3000} x T/clauses {0.05, 0.25},
            s = 5, 1 epoch, resampling {smote, none};
            architecture {two_stage, single_banks}
  TM mc     clauses {300, 1000} x T/clauses {0.05, 0.25} x {smote, none}
  scores    clipped (Phase 5), unclipped votes, validation-standardised
            (z-score of the unclipped score on the bank's / class's own
            validation rows)
  rules     global, classcond, margin; plus relmargin (top-two margin
            divided by |top1| + |top2|) on unclipped votes
  RF        n_estimators {10, 30, 100} x max_leaf_nodes {64, 512, 4096, None}
            (max_features 0.3, class_weight balanced), boolean / continuous
  XGBoost   n_estimators {10, 30, 100} x max_depth {3, 6} (lr 0.1,
            subsample 0.9, colsample 0.8, balanced weights), boolean /
            continuous; tree rules global, margin

For every candidate, direction and budget (1/5/10% of known validation rows
rejected): pseudo-unknown recall, known-attack macro F1, known rejection,
Normal false alarms, and J = harmonic mean of pseudo-unknown recall and
known-attack macro F1. Compact and native serialised model sizes per
configuration, and encoder sizes, for Task 3.

Writes ~/tm_scratch/phase6/<ds>/pair_<a>__<b>/results.json.

Usage: 51_nested_inner.py <unsw|cic> <famA> <famB>
       51_nested_inner.py unsw --verify <family>   (encoding == 09's, check)
"""
import importlib.util
import io
import json
import lzma
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import banks  # noqa: E402
import openset_core as core  # noqa: E402
import tm_fast  # noqa: E402

def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

w2 = _load("w2", "00b_build_windows_v2.py")
m09 = _load("m09", "09_openset_preprocess.py")
ss = _load("ss", "24_single_stage.py")
ev = ss.ev

SCRATCH = Path.home() / "tm_scratch"
OUT = SCRATCH / "phase6"
UNK = 99
SEED = 42
BUDGETS = [0.01, 0.05, 0.10]
VAL_NORMAL_CAP = 50000
BANK_MAX_POS = 10000
MC_PER_CLASS = 10000
N_WORKERS = 7
TREE_JOBS = 8

BANK_GRID = [{"clauses": c, "T": max(1, int(round(c * r))), "s": 5.0, "epochs": 1}
             for c in (100, 300, 1000, 3000) for r in (0.05, 0.25)]
MC_GRID = [{"clauses": c, "T": max(1, int(round(c * r))), "s": 5.0, "epochs": 1}
           for c in (300, 1000) for r in (0.05, 0.25)]
RF_GRID = [{"n_estimators": n, "max_leaf_nodes": l, "max_features": 0.3, "class_weight": "balanced"}
           for n in (10, 30, 100) for l in (64, 512, 4096, None)]
XGB_GRID = [{"n_estimators": n, "max_depth": d, "learning_rate": 0.1, "subsample": 0.9,
             "colsample_bytree": 0.8} for n in (10, 30, 100) for d in (3, 6)]
RESAMPLING = ["smote", "none"]

# ======================= serialised size (Task 3) =======================

def packed_bytes(obj):
    """The one serialisation used for every component of every model:
    pickle (protocol 5) of plain numpy arrays / lists, then LZMA preset 9."""
    return len(lzma.compress(pickle.dumps(obj, protocol=5), preset=9))

def tm_compact(models):
    """Only what inference needs: per class, the include masks of non-empty
    clauses (bit-packed) and their weights."""
    out = []
    for m in models:
        cls = []
        for inc, w in zip(m["include"], m["weights"]):
            keep = inc.any(axis=1)
            # smallest signed integer type that holds the weights: int8 for
            # unweighted clauses (+/-1); weighted clauses can exceed 127, and
            # the int8 cast used before the audit wrapped them (audit issue A3)
            wk = w[keep]
            dt = next(t for t in (np.int8, np.int16, np.int32)
                      if wk.size == 0 or np.abs(wk).max() <= np.iinfo(t).max)
            cls.append((np.packbits(inc[keep], axis=1), wk.astype(dt)))
        out.append((int(m["T"]), cls))
    return out

def tm_native_bytes(models):
    tot = 0
    for m in models:
        b = io.BytesIO()
        tm_fast.save_model(m, b)
        tot += len(b.getvalue())
    return tot

def rf_compact(rf):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        val = t.value[:, 0, :]
        val = val / np.maximum(val.sum(1, keepdims=True), 1e-12)
        trees.append((t.children_left.astype(np.int32), t.children_right.astype(np.int32),
                      t.feature.astype(np.int32), t.threshold.astype(np.float32),
                      val[leaf].astype(np.float32)))
    return trees

def xgb_compact(xg):
    raw = json.loads(xg.get_booster().save_raw("json"))
    trees = raw["learner"]["gradient_booster"]["model"]["trees"]
    return [(np.array(t["left_children"], np.int32), np.array(t["right_children"], np.int32),
             np.array(t["split_indices"], np.int32), np.array(t["split_conditions"], np.float32))
            for t in trees] + [raw["learner"]["learner_model_param"]["base_score"]]

# ======================= data: UNSW-NB15 =======================

UNSW_WIN_COLS = [f"{s}_{x}" for s in ("short", "medium", "long") for x in w2.SUFFIXES]

def unsw_frame():
    df = pd.read_parquet(SCRATCH / "data_v2" / "temporal" / "train_windowed.parquet")
    df = df[[c for c in df.columns if c not in UNSW_WIN_COLS and c != "__index_level_0__"]]
    df["attack_cat"] = df["attack_cat"].astype(str).str.strip().replace(m09.LABEL_FIXES)
    return df

def unsw_windows(df, keep):
    """medium windows over the flows in `keep` (stored row order kept)."""
    sub = df.loc[keep].reset_index(drop=True)
    f = w2.build(sub, ["medium"], True)
    out = pd.DataFrame(np.nan, index=df.index, columns=f.columns)
    out.loc[keep] = f.to_numpy()
    return out

def unsw_encode(fit_df, others):
    """09's medium-scale literals: thresholds fitted on fit_df only."""
    levels = m09.QUANTILE_LEVELS
    base_cols = [c for c in fit_df.columns
                 if c not in m09.DROP_COLS + m09.CATEGORICAL_COLS + ["attack_cat"]
                 and not c.startswith(tuple(f"{sc}_" for sc in m09.WINDOW_SCALES))]
    F, O = [], [[] for _ in others]
    enc_state = {"quantiles": [], "relational": []}
    def qcol(col):
        fb, obs, _ = m09.quantile_literals(fit_df[col].to_numpy(np.float64),
                                           [o[col].to_numpy(np.float64) for o in others], col, levels)
        enc_state["quantiles"].append(np.nanquantile(fit_df[col].to_numpy(np.float64), levels)
                                      .astype(np.float32))
        F.append(fb)
        for i, ob in enumerate(obs):
            O[i].append(ob)
    for col in base_cols:
        qcol(col)
    from sklearn.preprocessing import OneHotEncoder
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.uint8)
    oh.fit(fit_df[m09.CATEGORICAL_COLS])
    enc_state["categories"] = [list(map(str, c)) for c in oh.categories_]
    F.append(oh.transform(fit_df[m09.CATEGORICAL_COLS]))
    for i, o in enumerate(others):
        O[i].append(oh.transform(o[m09.CATEGORICAL_COLS]))
    bb = lambda d: (d[m09.BINARY_PASSTHROUGH_COLS].fillna(0).to_numpy(np.float64) > 0).astype(np.uint8)
    F.append(bb(fit_df))
    for i, o in enumerate(others):
        O[i].append(bb(o))
    def rel(d, t):
        ratio = (d["sbytes"] + 1) / (d["dbytes"] + 1)
        cols = [(ratio > 2).to_numpy(), (ratio < 0.5).to_numpy()]
        for (c1, c2), (t1, t2) in zip(((("ct_dst_ltm", "ct_srv_dst")), ("synack", "tcprtt")), t):
            cols.append(((d[c1] > t1) & (d[c2] > t2)).to_numpy())
        return np.stack(cols, 1).astype(np.uint8)
    t = [(np.nanquantile(fit_df["ct_dst_ltm"], 0.75), np.nanquantile(fit_df["ct_srv_dst"], 0.75)),
         (np.nanquantile(fit_df["synack"], 0.75), np.nanquantile(fit_df["tcprtt"], 0.75))]
    enc_state["relational"] = np.array(t, np.float32)
    F.append(rel(fit_df, t))
    for i, o in enumerate(others):
        O[i].append(rel(o, t).reshape(len(o), -1))
    for suf in m09.WINDOW_FEATURE_SUFFIXES:
        qcol(f"medium_{suf}")
    return (np.concatenate(F, 1), [np.concatenate(o, 1) for o in O],
            {"quantiles": np.stack(enc_state["quantiles"]), "categories": enc_state["categories"],
             "relational": enc_state["relational"]})

def unsw_continuous(fit_df, others):
    """20's continuous_medium input: per-flow + medium windows, categorical
    columns as codes of the fit categories."""
    cols = [c for c in fit_df.columns if c not in m09.DROP_COLS + ["attack_cat"]
            and not c.startswith(("short_", "long_"))]
    outs = [d[cols].copy() for d in [fit_df] + others]
    cats_state = []
    for c in m09.CATEGORICAL_COLS:
        cats = pd.Categorical(outs[0][c])
        cats_state.append(list(map(str, cats.categories)))
        for d in outs:
            d[c] = pd.Categorical(d[c], categories=cats.categories).codes
    f32 = lambda d: np.nan_to_num(d.to_numpy(np.float32), nan=0, posinf=0, neginf=0)
    return [f32(d) for d in outs], {"categories": cats_state}

def unsw_pair(a, b):
    df = unsw_frame()
    names = sorted(df["attack_cat"].unique())
    cls = {n: i for i, n in enumerate(names)}
    y_all = df["attack_cat"].map(cls).to_numpy()
    ia, ib = cls[a], cls[b]
    known = (y_all != ia) & (y_all != ib)
    order = np.argsort(df["ts"].to_numpy()[known], kind="stable")
    kts = df["ts"].to_numpy()[known][order]
    val_time = kts[int(len(kts) * (1 - m09.VAL_FRACTION))]
    ts = df["ts"].to_numpy()
    Wk = unsw_windows(df, known)
    dk = pd.concat([df, Wk], axis=1)
    fit_m = known & (ts < val_time)
    val_m = known & (ts >= val_time)
    pu = {}
    for outer, inner, io_ in ((a, b, ib), (b, a, ia)):
        io_out = cls[outer]
        keep = (y_all != io_out) & ~((y_all == io_) & (ts < val_time))
        W = unsw_windows(df, keep)
        rows = (y_all == io_) & (ts >= val_time)
        pu[(outer, inner)] = pd.concat([df.loc[rows], W.loc[rows]], axis=1).reset_index(drop=True)
    fit_df = dk.loc[fit_m].reset_index(drop=True)
    val_df = dk.loc[val_m].reset_index(drop=True)
    y_fit, y_val = y_all[fit_m], y_all[val_m]
    vsub = val_subsample(y_val, cls["Normal"])
    val_df, y_val = val_df.loc[vsub].reset_index(drop=True), y_val[vsub]
    keys = list(pu)
    X_fit, X_others, enc_bool = unsw_encode(fit_df, [val_df] + [pu[k] for k in keys])
    C_all, enc_cont = unsw_continuous(fit_df, [val_df] + [pu[k] for k in keys])
    return dict(names=names, ni=cls["Normal"], X_fit=X_fit, y_fit=y_fit, X_val=X_others[0], y_val=y_val,
                X_pu={k: X_others[1 + i] for i, k in enumerate(keys)}, C_fit=C_all[0], C_val=C_all[1],
                C_pu={k: C_all[2 + i] for i, k in enumerate(keys)}, enc_bool=enc_bool,
                enc_cont=enc_cont, val_time=str(val_time),
                resample=lambda X, y, st: m09.resample_fit(X, y, st)[:2],
                cap_idx=lambda y: cap_index(y))

def val_subsample(y_val, ni):
    rng = np.random.default_rng(0)
    nrm = np.where(y_val == ni)[0]
    keep = np.ones(len(y_val), bool)
    if len(nrm) > VAL_NORMAL_CAP:
        keep[nrm] = False
        keep[rng.choice(nrm, VAL_NORMAL_CAP, replace=False)] = True
    return keep

def cap_index(y):
    """09 / 20's cap of majority classes at 40,000 (same RNG sequence)."""
    rng = np.random.default_rng(m09.RANDOM_STATE)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        keep.append(rng.choice(idx, m09.PER_CLASS_CAP, replace=False) if len(idx) > m09.PER_CLASS_CAP else idx)
    return np.concatenate(keep)

# ======================= data: CICIDS2017 =======================

def cic_cache():
    c40 = _load("c40", "40_cicids_prepare.py")
    cd = SCRATCH / "data_cic" / "cache"
    if not (cd / "V.npy").exists():
        cd.mkdir(parents=True, exist_ok=True)
        df, V, num_cols = c40.load(SCRATCH / "cicids2017" / "raw" / "csv")
        V[~np.isfinite(V)] = np.nan
        df.to_parquet(cd / "frame.parquet")
        np.save(cd / "V.npy", V)
        json.dump(num_cols, open(cd / "num_cols.json", "w"))
    df = pd.read_parquet(cd / "frame.parquet")
    V = np.load(cd / "V.npy", mmap_mode="r")
    return c40, df, V, json.load(open(cd / "num_cols.json"))

def cic_pair(a, b):
    c40, df, V, num_cols = cic_cache()
    names = sorted(c40.FAMILIES + ["Normal"])
    cls = {n: i for i, n in enumerate(names)}
    labelled = df["family"].notna().to_numpy()
    y_all = np.full(len(df), -1, np.int64)
    y_all[labelled] = df.loc[labelled, "family"].map(cls).to_numpy()
    part = c40.split_by_class(df)
    ia, ib = cls[a], cls[b]
    not_test = part != "test"                       # unlabelled context rows have part ""
    known = (y_all >= 0) & (y_all != ia) & (y_all != ib)
    Wk = c40.windows(df, not_test & (y_all != ia) & (y_all != ib)).to_numpy(np.float32)
    fit_m = known & (part == "fit")
    val_m = known & (part == "val")
    vsub = val_subsample(y_all[val_m], cls["Normal"])
    val_idx = np.flatnonzero(val_m)[vsub]
    fit_idx = np.flatnonzero(fit_m)
    pu_idx, pu_W = {}, {}
    for outer, inner in ((a, b), (b, a)):
        io_, oo = cls[inner], cls[outer]
        keep = not_test & (y_all != oo) & ~((y_all == io_) & (part == "fit"))
        W = c40.windows(df, keep).to_numpy(np.float32)
        rows = np.flatnonzero((y_all == io_) & (part == "val"))
        pu_idx[(outer, inner)], pu_W[(outer, inner)] = rows, W[rows]
        del W
    num = lambda idx, W: np.concatenate([np.asarray(V[idx]), W], 1)
    Xn_fit, Xn_val = num(fit_idx, Wk[fit_idx]), num(val_idx, Wk[val_idx])
    keys = list(pu_idx)
    Xn_pu = [num(pu_idx[k], pu_W[k]) for k in keys]
    thr = np.nanquantile(Xn_fit, c40.QUANTILE_LEVELS, axis=0)
    lit_fit, lits = c40.quantile_encode(Xn_fit, [Xn_val] + Xn_pu)
    from sklearn.preprocessing import OneHotEncoder
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.uint8)
    oh.fit(df.loc[fit_idx, ["Protocol"]].astype(str))
    P = lambda idx: oh.transform(df.loc[idx, ["Protocol"]].astype(str))
    X_fit = np.concatenate([lit_fit, P(fit_idx)], 1)
    Xo = [np.concatenate([l, P(i)], 1) for l, i in zip(lits, [val_idx] + [pu_idx[k] for k in keys])]
    proto_code = pd.Categorical(df["Protocol"].astype(str)).codes.astype(np.float32)
    C = lambda Xn, idx: np.concatenate([np.nan_to_num(Xn, nan=0.0), proto_code[idx][:, None]], 1)
    Cs = [C(Xn_fit, fit_idx), C(Xn_val, val_idx)] + [C(x, pu_idx[k]) for x, k in zip(Xn_pu, keys)]
    rng_res = lambda X, y, st: c40.resample(X, y, st, np.random.default_rng(c40.RANDOM_STATE))[:2]
    return dict(names=names, ni=cls["Normal"], X_fit=X_fit, y_fit=y_all[fit_idx], X_val=Xo[0],
                y_val=y_all[val_idx], X_pu={k: Xo[1 + i] for i, k in enumerate(keys)},
                C_fit=Cs[0], C_val=Cs[1], C_pu={k: Cs[2 + i] for i, k in enumerate(keys)},
                enc_bool={"quantiles": thr.astype(np.float32), "categories": [list(map(str, oh.categories_[0]))]},
                enc_cont={"categories": [list(map(str, pd.Categorical(df["Protocol"].astype(str)).categories))]},
                val_time="per-class", resample=rng_res, cap_idx=lambda y: cic_cap(c40, y))

def cic_cap(c40, y):
    rng = np.random.default_rng(c40.RANDOM_STATE)
    keep = []
    for c in np.unique(y):
        i = np.where(y == c)[0]
        keep.append(rng.choice(i, c40.PER_CLASS_CAP, replace=False) if len(i) > c40.PER_CLASS_CAP else i)
    return np.concatenate(keep)

# ======================= TM training =======================

def fit_mc(cfg, X, y, seed, checkpoints=None):
    """Multi-class TM with the configuration's epochs (or the given
    checkpoints), clauses, T, s and weighting. Revision 2 (audit Task 6): the
    original _mc_worker called fit() once whatever cfg["epochs"] said and
    hard-coded weighted_clauses=False. Returns ({epoch: model}, tm)."""
    np.random.seed(seed)
    tm = banks.make_tm(cfg)
    Xc = np.ascontiguousarray(X, dtype=np.uint32)
    models = banks.fit_epochs(tm, Xc, np.asarray(y).astype(np.uint32), checkpoints or [banks.epochs_of(cfg)])
    tm_fast.verify_against_tmu(tm, Xc[:300], n=300)
    return models, tm

def _mc_worker(job):
    key, cfg, X, y = job
    return key, fit_mc(cfg, X, y, SEED)[0]

def _bank_worker(job):
    name, Xb, yb, cfg, seed = job
    return name, banks._train_one((name, Xb, yb, cfg, seed, None, None))[1]

def train_all(fit_sets, fams, ni):
    """One pool for every bank of every configuration and every multi-class
    TM, so the workers stay busy. Returns {("bank", st, ci): {bank: model},
    ("mc", st, ci): (model, classes)}."""
    jobs = []
    mc_classes = {}
    for st, (X, y) in fit_sets.items():
        for ci, cfg in enumerate(BANK_GRID):
            rng = np.random.default_rng(SEED)            # banks.train_banks' sampling sequence
            Xb, yb = banks.balanced_binary(X, y, [ni], rng, BANK_MAX_POS)
            jobs.append(((("bank", st, ci), "normal"), Xb, yb, cfg, SEED))
            for c in fams:
                Xb, yb = banks.balanced_binary(X, y, [c], rng, BANK_MAX_POS)
                jobs.append(((("bank", st, ci), f"fam{c}"), Xb, yb, cfg, SEED))
        rng = np.random.default_rng(SEED)
        idx = np.concatenate([rng.choice(np.where(y == c)[0], min(MC_PER_CLASS, int((y == c).sum())),
                                         replace=False) for c in np.unique(y)])
        classes = sorted(np.unique(y).tolist())
        enc = {c: i for i, c in enumerate(classes)}
        Xs, ys = X[idx], np.array([enc[c] for c in y[idx]])
        for ci, cfg in enumerate(MC_GRID):
            mc_classes[("mc", st, ci)] = classes
            jobs.append(("MC", ("mc", st, ci), cfg, Xs, ys))
    # longest first
    def cost(j):
        return (j[2]["clauses"] * 9 * 4) if j[0] == "MC" else j[3]["clauses"]
    jobs.sort(key=cost, reverse=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(N_WORKERS, maxtasksperchild=1) as pool:
        res = pool.map(_dispatch, jobs, chunksize=1)
    out = {}
    for key, m in res:                         # the model after the configured number of epochs
        if key[0] == "mc":
            out[key] = (m[max(m)], mc_classes[key])
        else:
            (k, bank) = key
            out.setdefault(k, {})[bank] = m[max(m)]
    return out

def _dispatch(job):
    if job[0] == "MC":
        _, key, cfg, X, y = job
        return _mc_worker((key, cfg, X, y))
    (key, Xb, yb, cfg, seed) = job
    name, ck = _bank_worker((key, Xb, yb, cfg, seed))
    return name, ck

# ======================= decisions =======================

class RelCal(ev.Calibrated):
    def parts(self, b, f):
        s_known, _, best, gated = super().parts(b, f)
        top = np.sort(f, axis=1)
        m = (top[:, -1] - top[:, -2]) / (np.abs(top[:, -1]) + np.abs(top[:, -2]) + 1.0)
        return s_known, m, best, gated

class RelSingle(ss.SingleStage):
    def parts(self, s):
        top = np.sort(s, axis=1)
        j = s.argmax(1)
        m = (top[:, -1] - top[:, -2]) / (np.abs(top[:, -1]) + np.abs(top[:, -2]) + 1.0)
        return top[:, -1], m, self.classes[j], j

def jit(x, seed):
    """LEGACY ONLY (TM_LEGACY_DECISIONS=1): Phases 5-6 added this seeded
    perturbation to every score matrix. It decided class ties at random and
    depended on each row's position in its array (audit revision 2, Task 3)."""
    return x + np.random.default_rng(seed).uniform(0, 1e-3, x.shape)

def _margin(V, clip, T):
    if V.ndim == 2:
        return np.clip(V, -T, T).astype(np.float64) if clip else V.astype(np.float64)
    if clip:
        c = np.clip(V, -T, T)
        return (c[..., 1] - c[..., 0]).astype(np.float64)
    return (V[..., 1] - V[..., 0]).astype(np.float64)

def mech_scores(votes_val, votes_pu, T, y_val, own_rows, return_params=False):
    """votes: (N, K, 2) for banks -> margins, or (N, K) for mc. Returns
    {mechanism: (val (N, K), [pu (n, K)...])}.

    Revision 2 (default): the ORIGINAL TM scores, no perturbation. zcal's
    location and scale come from the unperturbed unclipped validation scores
    (own-class rows when there are >= 20 of them, else all validation rows),
    with the scale floored at one vote (openset_core.standardise_params), and
    the same fitted parameters are applied to every other array. With
    return_params, also returns the fitted zcal parameters."""
    if core.LEGACY:
        out = mech_scores_legacy(votes_val, votes_pu, T, y_val, own_rows)
        return (out, None) if return_params else out
    out = {}
    for mech, clip in (("clipped", True), ("unclipped", False)):
        out[mech] = (_margin(votes_val, clip, T), [_margin(x, clip, T) for x in votes_pu])
    v, p = out["unclipped"]
    mu, sd, info = core.standardise_params(v, own_rows)
    out["zcal"] = ((v - mu) / sd, [(x - mu) / sd for x in p])
    return (out, info) if return_params else out

def mech_scores_legacy(votes_val, votes_pu, T, y_val, own_rows):
    """ORIGINAL (Phase 6): jitter is added on the integer scale before any
    transformation, and zcal's mean / sd are computed from the JITTERED
    scores with an sd floor of 1e-6 (audit revision 2, Tasks 3-4)."""
    def margin(V, clip):
        if V.ndim == 2:
            return np.clip(V, -T, T) if clip else V.astype(np.float64)
        if clip:
            c = np.clip(V, -T, T)
            return (c[..., 1] - c[..., 0]).astype(np.float64)
        return (V[..., 1] - V[..., 0]).astype(np.float64)
    out = {}
    for mech, clip in (("clipped", True), ("unclipped", False)):
        v = jit(margin(votes_val, clip), 1)
        p = [jit(margin(x, clip), 2 + i) for i, x in enumerate(votes_pu)]
        out[mech] = (v, p)
    v, p = out["unclipped"]
    mu = np.array([v[own_rows[k], k].mean() if own_rows[k].sum() >= 20 else v[:, k].mean() for k in range(v.shape[1])])
    sd = np.array([v[own_rows[k], k].std() if own_rows[k].sum() >= 20 else v[:, k].std() for k in range(v.shape[1])])
    sd = np.maximum(sd, 1e-6)
    out["zcal"] = ((v - mu) / sd, [(x - mu) / sd for x in p])
    return out

def inner_metrics(y_val, vp, hp, fams, ni):
    known_f = precision_recall_fscore_support(y_val, vp, labels=list(fams), average="macro",
                                              zero_division=0)[2]
    rec = float((hp == UNK).mean()) if len(hp) else float("nan")
    J = 0.0 if (rec + known_f) == 0 else 2 * rec * known_f / (rec + known_f)
    return {"pu_recall": rec, "katk_f1": float(known_f), "J": float(J),
            "known_rej": float((vp == UNK).mean()),
            "normal_fa": float((vp[y_val == ni] != ni).mean()), "n_pu": int(len(hp))}

def infeasible_row(thr, n_pu):
    """Revision 2: a calibration that cannot meet its budget is recorded, with
    no metrics, and excluded from selection (54 drops candidates with any
    infeasible row)."""
    nan = float("nan")
    return {"feasible": False, "pu_recall": nan, "katk_f1": nan, "J": nan, "known_rej": nan,
            "normal_fa": nan, "n_pu": int(n_pu), "min_rejected": thr.get("min_rejected"), "kmax": thr.get("kmax")}

def eval_banks(vs, pus, keys, y_val, fams, ni):
    """vs: (N, 1+F) scores [normal, fams...]; two_stage and single_banks."""
    rows = []
    r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": list(fams),
         "meta": {"normal_idx": ni, "unknown_label": UNK}}
    classes = [ni] + list(fams)
    for rule in ("global", "classcond", "margin", "relmargin"):
        cal = (RelCal if rule == "relmargin" else ev.Calibrated)(r)
        sgl = (RelSingle if rule == "relmargin" else ss.SingleStage)(classes, vs, y_val, UNK)
        rr = "margin" if rule == "relmargin" else rule
        for b in BUDGETS:
            thr = cal.calibrate(rr, b)
            if thr.get("feasible", True):
                vp = cal.predict(rr, vs[:, 0], vs[:, 1:], thr)[0]
            for k, ps in zip(keys, pus):
                met = (inner_metrics(y_val, vp, cal.predict(rr, ps[:, 0], ps[:, 1:], thr)[0], fams, ni)
                       if thr.get("feasible", True) else infeasible_row(thr, len(ps)))
                rows.append({"arch": "two_stage", "rule": rule, "budget": b, "outer": k[0], "inner": k[1],
                             "feasible": True, **met})
            thr = sgl.calibrate(rr, b)
            if thr.get("feasible", True):
                vp = sgl.predict(rr, vs, thr)[0]
            for k, ps in zip(keys, pus):
                met = (inner_metrics(y_val, vp, sgl.predict(rr, ps, thr)[0], fams, ni)
                       if thr.get("feasible", True) else infeasible_row(thr, len(ps)))
                rows.append({"arch": "single_banks", "rule": rule, "budget": b, "outer": k[0], "inner": k[1],
                             "feasible": True, **met})
    return rows

def eval_single(classes, vs, pus, keys, y_val, fams, ni, arch, rules):
    rows = []
    for rule in rules:
        sgl = (RelSingle if rule == "relmargin" else ss.SingleStage)(classes, vs, y_val, UNK)
        rr = "margin" if rule == "relmargin" else rule
        for b in BUDGETS:
            thr = sgl.calibrate(rr, b)
            if thr.get("feasible", True):
                vp = sgl.predict(rr, vs, thr)[0]
            for k, ps in zip(keys, pus):
                met = (inner_metrics(y_val, vp, sgl.predict(rr, ps, thr)[0], fams, ni)
                       if thr.get("feasible", True) else infeasible_row(thr, len(ps)))
                rows.append({"arch": arch, "rule": rule, "budget": b, "outer": k[0], "inner": k[1],
                             "feasible": True, **met})
    return rows

def tree_eval(proba_val, proba_pu, classes, keys, y_val, fams, ni):
    rows = []
    classes = np.asarray(classes)
    rng = np.random.default_rng(SEED)
    def parts(P):
        top = np.sort(P, 1)
        return top[:, -1], top[:, -1] - top[:, -2], classes[P.argmax(1)]
    vt, vm, va = parts(proba_val)
    pp = [parts(p) for p in proba_pu]
    for rule in ("global", "margin"):
        if core.LEGACY:        # original: 1e-7 jitter and round()
            nv = (-vt if rule == "global" else -vm) + rng.uniform(0, 1e-7, len(vt))
            nps = [(-t if rule == "global" else -m) + rng.uniform(0, 1e-7, len(t)) for t, m, _ in pp]
        else:                  # revision 2: original probabilities, strict floor budget, ties kept
            nv = (-vt if rule == "global" else -vm).astype(np.float64)
            nps = [(-t if rule == "global" else -m).astype(np.float64) for t, m, _ in pp]
        for b in BUDGETS:
            if core.LEGACY:
                kk = int(round(b * len(nv)))
                theta = float(np.sort(nv)[::-1][kk])
            else:
                theta = core.topk_threshold(nv, core.max_rejections(b, len(nv)))["theta"]
            vp = np.where(nv > theta, UNK, va)
            for k, n, (_, _, a) in zip(keys, nps, pp):
                hp = np.where(n > theta, UNK, a)
                rows.append({"rule": rule, "budget": b, "outer": k[0], "inner": k[1],
                             **inner_metrics(y_val, vp, hp, fams, ni)})
    return rows

# ======================= main =======================

def run_pair(ds, a, b):
    out_dir = OUT / ds / f"pair_{a.lower()}__{b.lower()}"
    if (out_dir / "results.json").exists():
        print("exists", out_dir)
        return
    t0 = time.perf_counter()
    D = (unsw_pair if ds == "unsw" else cic_pair)(a, b)
    ni = D["ni"]
    keys = list(D["X_pu"])
    fams = sorted(set(np.unique(D["y_fit"]).tolist()) - {ni})
    y_val = D["y_val"]
    print(f"{ds} {{{a},{b}}}: fit {D['X_fit'].shape} val {D['X_val'].shape} "
          f"pu {[len(D['X_pu'][k]) for k in keys]} prep {time.perf_counter()-t0:.0f}s", flush=True)
    sizes = {"enc_bool": packed_bytes(D["enc_bool"]), "enc_cont": packed_bytes(D["enc_cont"])}
    results = {"pair": [a, b], "keys": [list(k) for k in keys], "n_val": int(len(y_val)),
               "n_pu": {f"{k[0]}>{k[1]}": int(len(D["X_pu"][k])) for k in keys},
               "val_time": D["val_time"], "sizes": sizes, "tm": [], "trees": []}

    # ---------- TM ----------
    t1 = time.perf_counter()
    fit_sets = {st: D["resample"](D["X_fit"], D["y_fit"], st) for st in RESAMPLING}
    trained = train_all(fit_sets, fams, ni)
    print(f"  TM trained in {time.perf_counter()-t1:.0f}s", flush=True)
    t1 = time.perf_counter()
    order = ["normal"] + [f"fam{c}" for c in fams]
    own_b = [y_val == ni] + [y_val == c for c in fams]
    for key, val in trained.items():
        kind, st, ci = key
        if kind == "bank":
            models = [val[n] for n in order]
            T = models[0]["T"]
            vv = np.stack([tm_fast.class_votes(m, D["X_val"]) for m in models], 1)
            vpu = [np.stack([tm_fast.class_votes(m, D["X_pu"][k]) for m in models], 1) for k in keys]
            cfg = BANK_GRID[ci]
            size = {"compact": packed_bytes(tm_compact(models)), "native": tm_native_bytes(models)}
            sat = float((np.abs(vv) > T).any(axis=2).mean())
            for mech, (vs, ps) in mech_scores(vv, vpu, T, y_val, own_b).items():
                for row in eval_banks(vs, ps, keys, y_val, fams, ni):
                    if row["rule"] == "relmargin" and mech != "unclipped":
                        continue
                    results["tm"].append({"family": "banks", "resampling": st, "cfg": cfg, "mech": mech,
                                          "size": size, "sat_any_bank": sat, **row})
        else:
            m, classes = val
            T = m["T"]
            vv = tm_fast.class_votes(m, D["X_val"])
            vpu = [tm_fast.class_votes(m, D["X_pu"][k]) for k in keys]
            cfg = MC_GRID[ci]
            size = {"compact": packed_bytes(tm_compact([m])), "native": tm_native_bytes([m])}
            own = [y_val == c for c in classes]
            for mech, (vs, ps) in mech_scores(vv, vpu, T, y_val, own).items():
                rules = ["global", "classcond", "margin"] + (["relmargin"] if mech == "unclipped" else [])
                for row in eval_single(classes, vs, ps, keys, y_val, fams, ni, "single_mc", rules):
                    results["tm"].append({"family": "mc", "resampling": st, "cfg": cfg, "mech": mech,
                                          "size": size, "sat_any_bank": float((np.abs(vv) > T).any(1).mean()),
                                          **row})
    print(f"  TM scored in {time.perf_counter()-t1:.0f}s", flush=True)

    # ---------- trees ----------
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    t1 = time.perf_counter()
    cap = D["cap_idx"](D["y_fit"])
    yc = D["y_fit"][cap]
    classes = sorted(np.unique(yc).tolist())
    enc = {c: i for i, c in enumerate(classes)}
    yce = np.array([enc[c] for c in yc])
    w = len(yce) / (len(classes) * np.bincount(yce))
    for rep, Xf, Xv, Xp in (("boolean", D["X_fit"][cap], D["X_val"], D["X_pu"]),
                            ("continuous", D["C_fit"][cap], D["C_val"], D["C_pu"])):
        Xf = Xf.astype(np.float32); Xv = Xv.astype(np.float32)
        Xpl = [Xp[k].astype(np.float32) for k in keys]
        for p in RF_GRID:
            m = RandomForestClassifier(random_state=SEED, n_jobs=TREE_JOBS, **p).fit(Xf, yc)
            size = {"compact": packed_bytes(rf_compact(m)), "native": packed_bytes(m)}
            for row in tree_eval(m.predict_proba(Xv), [m.predict_proba(x) for x in Xpl], m.classes_,
                                 keys, y_val, fams, ni):
                results["trees"].append({"model": "rf", "repr": rep, "cfg": p, "size": size, **row})
        for p in XGB_GRID:
            m = XGBClassifier(random_state=SEED, n_jobs=TREE_JOBS, tree_method="hist",
                              eval_metric="mlogloss", **p).fit(Xf, yce, sample_weight=w[yce])
            size = {"compact": packed_bytes(xgb_compact(m)), "native": packed_bytes(m)}
            for row in tree_eval(m.predict_proba(Xv), [m.predict_proba(x) for x in Xpl], classes,
                                 keys, y_val, fams, ni):
                results["trees"].append({"model": "xgb", "repr": rep, "cfg": p, "size": size, **row})
    print(f"  trees in {time.perf_counter()-t1:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out_dir / "results.json", "w"), default=float)
    print(f"  done in {time.perf_counter()-t0:.0f}s -> {out_dir}", flush=True)

def verify(fam):
    """With only `fam` removed, the encoding must reproduce 09's X_val."""
    src = SCRATCH / "data_v2" / f"temporal_excl_{fam.lower()}" / "train_windowed.parquet"
    tr = pd.read_parquet(src)
    tr["attack_cat"] = tr["attack_cat"].astype(str).str.strip().replace(m09.LABEL_FIXES)
    tr = tr.sort_values("ts").reset_index(drop=True)
    tr = tr.loc[tr["attack_cat"] != fam].reset_index(drop=True)
    vt = tr["ts"].iloc[int(len(tr) * (1 - m09.VAL_FRACTION))]
    fit_df, val_df = tr.loc[tr["ts"] < vt].reset_index(drop=True), tr.loc[tr["ts"] >= vt].reset_index(drop=True)
    _, (Xv,), _ = unsw_encode(fit_df, [val_df])
    ref = np.load(SCRATCH / "data_v2" / f"openset_medium_{fam.lower()}" / "X_val.npy")
    print("encoding identical to 09:", np.array_equal(Xv, ref), Xv.shape, ref.shape)

if __name__ == "__main__":
    if sys.argv[2] == "--verify":
        verify(sys.argv[3])
    else:
        run_pair(sys.argv[1], sys.argv[2], sys.argv[3])
