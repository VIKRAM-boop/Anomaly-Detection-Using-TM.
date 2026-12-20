"""
Shared machinery for the TM implementation audit's diagnostic experiments
(72_diagnostics.py; TM_IMPLEMENTATION_AUDIT.md, Tasks 3-6 and 10).

Data: one representative inner-loop PAIR per dataset, built with Phase 6's
own code (51.unsw_pair / 51.cic_pair): families a and b are absent from
training; direction (outer a, inner b) has b's validation-period rows as
pseudo-unknowns, and vice versa. No outer test row is read. The pseudo-
unknown rows of each direction are split into two interleaved halves:
"sel" (used for every selection: configuration, epoch, rejection logic) and
"rep" (used only for reporting). Known validation rows serve calibration and
the known-class metrics, as in Phase 6.

Arrays are written once to ~/tm_scratch/audit/<ds>/ and memory-mapped by
the worker processes, which receive row indices only. tmu keeps two uint32
copies of whatever it is fitted on, so large samples are fed to fit() in
shuffled chunks of CHUNK rows: one epoch = one random permutation of the
sample (drawn from numpy's global generator, seeded per model), fitted chunk
by chunk with shuffle=False -- the same visiting order as a single shuffled
pass.
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import openset_core as core  # noqa: E402
import tm_fast  # noqa: E402

AUD = Path.home() / "tm_scratch" / "audit"
PAIRS = {"unsw": ("DoS", "Fuzzers"), "cic": ("DDoS", "PortScan")}
UNK = 99
BUDGETS = [0.01, 0.05, 0.10]
SEL_BUDGET = 0.05
CHUNK = 50000
N_WORKERS = int(os.environ.get("DC_WORKERS", 7))   # worker processes; results do not depend on it


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_N51 = None


def n51():
    global _N51
    if _N51 is None:
        _N51 = _load("n51", "51_nested_inner.py")
    return _N51


# ============================ data ============================

def save_packed(stem, X):
    """Boolean matrix stored bit-packed (disk is short): <stem>_packed.npy + <stem>_F.npy."""
    np.save(f"{stem}_packed.npy", np.packbits(np.asarray(X, dtype=bool), axis=1))
    np.save(f"{stem}_F.npy", np.array([X.shape[1]]))


def load_rows(d, stem, idx):
    """Rows idx (any order, repeats allowed) of a packed matrix, as uint8."""
    P = np.load(d / f"{stem}_packed.npy", mmap_mode="r")
    F = int(np.load(d / f"{stem}_F.npy")[0])
    u, inv = np.unique(idx, return_inverse=True)
    return np.unpackbits(np.asarray(P[u]), axis=1)[:, :F][inv]


def prep(ds, pair=None, d=None):
    """Build the pair with Phase 6's code and write it to disk (default: the
    revision-1 pair of PAIRS in AUD/<ds>; revision 2 passes any pair and its
    own directory)."""
    m = n51()
    a, b = pair or PAIRS[ds]
    D = (m.unsw_pair if ds == "unsw" else m.cic_pair)(a, b)
    d = Path(d) if d else AUD / ds
    d.mkdir(parents=True, exist_ok=True)
    save_packed(d / "X_fit", D["X_fit"])
    np.save(d / "y_fit.npy", D["y_fit"].astype(np.int64))
    np.save(d / "X_val.npy", D["X_val"].astype(np.uint8))
    np.save(d / "y_val.npy", D["y_val"].astype(np.int64))
    cap = D["cap_idx"](D["y_fit"])        # Phase 6 order (the "none" fit set's row order)
    np.save(d / "cap_idx.npy", cap)
    np.save(d / "C_cap.npy", D["C_fit"][cap].astype(np.float32))
    np.save(d / "C_val.npy", D["C_val"].astype(np.float32))
    dirs = []
    for k in D["X_pu"]:
        tag = f"{k[0]}>{k[1]}"
        dirs.append(tag)
        np.save(d / f"X_pu_{tag}.npy", D["X_pu"][k].astype(np.uint8))
        np.save(d / f"C_pu_{tag}.npy", D["C_pu"][k].astype(np.float32))
    # Phase 6's SMOTE fit set (the C0 reference used smote as well as none)
    Xs, ys = D["resample"](D["X_fit"], D["y_fit"], "smote")
    save_packed(d / "X_smote", Xs)
    np.save(d / "y_smote.npy", ys.astype(np.int64))
    # the "none" fit set of Phase 6 is exactly the capped real rows
    Xn, yn = D["resample"](D["X_fit"], D["y_fit"], "none")
    assert len(yn) == len(cap)
    fams = sorted(set(np.unique(D["y_fit"]).tolist()) - {D["ni"]})
    meta = {"ds": ds, "pair": [a, b], "names": D["names"], "ni": int(D["ni"]), "fams": fams,
            "dirs": dirs, "n_fit": int(len(D["y_fit"])), "n_val": int(len(D["y_val"])),
            "n_cap": int(len(cap)), "n_smote": int(len(ys)),
            "n_pu": {t: int(len(D["X_pu"][k])) for t, k in zip(dirs, D["X_pu"])},
            "fit_counts": {int(c): int((D["y_fit"] == c).sum()) for c in np.unique(D["y_fit"])},
            "val_counts": {int(c): int((D["y_val"] == c).sum()) for c in np.unique(D["y_val"])},
            "val_time": D["val_time"], "enc_bool_bytes": n51().packed_bytes(D["enc_bool"])}
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    return meta


class Data:
    def __init__(self, ds, d=None):
        d = Path(d) if d else AUD / ds
        self.ds, self.dir = ds, d
        self.meta = json.load(open(d / "meta.json"))
        self.ni, self.fams = self.meta["ni"], self.meta["fams"]
        self.classes = sorted([self.ni] + self.fams)
        self.y_fit = np.load(d / "y_fit.npy")
        self.y_smote = np.load(d / "y_smote.npy")
        self.X_val = np.load(d / "X_val.npy")
        self.y_val = np.load(d / "y_val.npy")
        self.cap = np.load(d / "cap_idx.npy")
        self.dirs = self.meta["dirs"]
        self.X_pu, self.C_pu = {}, {}
        for t in self.dirs:
            X = np.load(d / f"X_pu_{t}.npy")
            C = np.load(d / f"C_pu_{t}.npy")
            n = len(X)
            self.X_pu[t] = {"sel": X[0::2], "rep": X[1::2]}
            self.C_pu[t] = {"sel": C[0::2], "rep": C[1::2]}
        # fixed evaluation subsample of real fit rows for training metrics
        rng = np.random.default_rng(7)
        self.train_eval_idx = np.sort(np.concatenate(
            [rng.choice(np.flatnonzero(self.y_fit == c), min(3000, int((self.y_fit == c).sum())), replace=False)
             for c in self.classes]))

    def rows(self, src, idx):
        return load_rows(self.dir, "X_fit" if src == "fit" else "X_smote", np.sort(idx))


# ============================ samples ============================
# Every sample is (source, indices, labels): source "fit" (real rows of
# X_fit) or "smote" (Phase 6's SMOTE set). Indices may repeat (duplication
# oversampling); unique counts are reported.

def per_class_cap(y, cap, rng, classes=None):
    """At most `cap` rows per class (all rows of smaller classes)."""
    out = []
    for c in (classes if classes is not None else np.unique(y)):
        i = np.flatnonzero(y == c)
        out.append(rng.choice(i, cap, replace=False) if (cap is not None and len(i) > cap) else i)
    return np.concatenate(out)


def oversample(idx, y, rng, target=None):
    """Random duplication of each class's rows up to `target` (default: the
    largest class count) -- the TM counterpart of balanced class weights."""
    lab = y[idx]
    cls = np.unique(lab)
    n = target or max(int((lab == c).sum()) for c in cls)
    out = []
    for c in cls:
        i = idx[lab == c]
        out.append(i)
        if len(i) < n:
            out.append(rng.choice(i, n - len(i), replace=True))
    return np.concatenate(out)


def bank_sample(y, pos_class, pool, max_pos, neg_mode, rng, ni):
    """Indices for one binary bank: positives of pos_class (<= max_pos), and
    as many negatives drawn from `pool` (indices of eligible rows) by:
      random        uniform over the other rows (Phase 6; Normal dominates)
      proportional  per-class quotas proportional to each class's share
      stratified    equal quota per other known class (leftover quota
                    redistributed when a class runs out)
      balanced_attack  half the quota from Normal, half split equally over
                    the other attack families (for the Normal bank: equal
                    over the attack families)
    """
    pos = pool[y[pool] == pos_class]
    if max_pos is not None and len(pos) > max_pos:
        pos = rng.choice(pos, max_pos, replace=False)
    negpool = pool[y[pool] != pos_class]
    n = min(len(pos), len(negpool))
    if neg_mode == "random":
        neg = rng.choice(negpool, n, replace=False)
        return pos, neg
    other = np.unique(y[negpool])
    by = {c: negpool[y[negpool] == c] for c in other}
    if neg_mode == "proportional":
        share = np.array([len(by[c]) for c in other], float)
        quota = dict(zip(other, np.floor(share / share.sum() * n).astype(int)))
    elif neg_mode == "stratified":
        quota = dict(zip(other, [n // len(other)] * len(other)))
    elif neg_mode == "balanced_attack":
        atk = [c for c in other if c != ni]
        if pos_class == ni or ni not in other:
            quota = dict(zip(other, [n // len(other)] * len(other)))
        else:
            quota = {ni: n // 2}
            quota.update({c: (n - n // 2) // max(len(atk), 1) for c in atk})
    else:
        raise ValueError(neg_mode)
    # redistribute what small classes cannot supply
    take = {c: min(quota[c], len(by[c])) for c in other}
    short = n - sum(take.values())
    while short > 0:
        room = [c for c in other if len(by[c]) > take[c]]
        if not room:
            break
        share = max(1, short // len(room))                    # equal split per round
        for c in room:
            if short == 0:
                break
            add = min(len(by[c]) - take[c], share, short)
            take[c] += add
            short -= add
    neg = np.concatenate([rng.choice(by[c], take[c], replace=False) for c in other if take[c] > 0])
    return pos, neg


# ============================ training ============================

def _worker(job):
    """job: key, ds, source, idx (into source), labels (uint32 targets),
    cfg {clauses, T, s, weighted}, seed, checkpoints. Returns key ->
    {"models": {ep: model}, "time": {ep: seconds}, "n_rows", "n_unique"}."""
    import banks
    key, ds, source, idx, lab, cfg, seed, checkpoints = job[:8]
    native_idx = job[8] if len(job) > 8 else None        # validation rows for tmu's own predict()
    native_file = job[9] if len(job) > 9 else "X_val.npy"  # Phase 7: the outer test array
    base = Path(ds) if "/" in str(ds) else AUD / ds       # a pair directory, or the revision-1 AUD/<ds>
    np.random.seed(seed)
    tm = banks.make_tm(cfg)                                # revision 2: unknown keys raise
    uniq, inv = np.unique(idx, return_inverse=True)
    Xu = load_rows(base, "X_fit" if source == "fit" else "X_smote", uniq)   # unique rows, uint8
    out, times, t_tot, done = {}, {}, 0.0, 0
    small = len(idx) <= CHUNK
    if small:                                                 # exactly Phase 6's call: fit(X, y), tmu shuffles
        Xall = np.ascontiguousarray(Xu[inv], dtype=np.uint32)
    for ep in sorted(checkpoints):
        while done < ep:
            t0 = time.perf_counter()
            if small:
                tm.fit(Xall, lab)
            else:
                perm = np.random.permutation(len(idx))
                for s in range(0, len(perm), CHUNK):
                    p = perm[s:s + CHUNK]
                    tm.fit(np.ascontiguousarray(Xu[inv[p]], dtype=np.uint32),
                           np.ascontiguousarray(lab[p], dtype=np.uint32), shuffle=False)
            t_tot += time.perf_counter() - t0
            done += 1
        out[ep] = tm_fast.extract_tm(tm)
        times[ep] = t_tot
    v = np.ascontiguousarray(Xu[inv[:300]], dtype=np.uint32)
    tm_fast.verify_against_tmu(tm, v, n=len(v))               # native check, final checkpoint
    res = {"models": out, "time": times, "n_rows": int(len(idx)), "n_unique": int(len(uniq))}
    if native_idx is not None:                                # tmu's native closed-set prediction
        Xv = np.load(base / native_file, mmap_mode="r")
        t0 = time.perf_counter()
        res["native_pred"] = np.asarray(tm.predict(np.ascontiguousarray(Xv[native_idx], dtype=np.uint32)))
        res["native_pred_s"] = time.perf_counter() - t0
    return key, res


def train(jobs, n_workers=N_WORKERS):
    """Longest jobs first; one fresh process per model (tmu's C generator is
    never reseeded, so fresh processes are what makes a seed reproducible)."""
    jobs = sorted(jobs, key=lambda j: -len(j[3]) * j[5]["clauses"] * max(j[7]))
    with mp.get_context("spawn").Pool(n_workers, maxtasksperchild=1) as pool:
        return dict(pool.map(_worker, jobs, chunksize=1))


def base_of(D, st):
    """Phase 6's fit sets as (source, base indices, labels): "smote" = the
    SMOTE array; "none" = the capped real rows in Phase 6's order."""
    if st == "smote":
        return "smote", np.arange(len(D.y_smote)), D.y_smote
    return "fit", D.cap, D.y_fit[D.cap]


def bank_jobs(D, tag, cfg, seed, checkpoints, st="none", max_pos=10000, neg_mode="random",
              balance="undersample", base=None):
    """Jobs for a full bank set (Normal bank + one bank per known family).
    neg_mode "random" with balance "undersample" reproduces Phase 6
    (banks.balanced_binary, same random sequence). neg_mode "all" uses every
    other row as a negative; balance "oversample" then duplicates positives
    up to the negatives' count."""
    source, b_idx, yb = base if base is not None else base_of(D, st)
    rng = np.random.default_rng(seed)
    pool = np.arange(len(b_idx))
    jobs, info = [], {}
    for name, c in [("normal", D.ni)] + [(f"fam{c}", c) for c in D.fams]:
        if neg_mode == "all":
            pos = pool[yb == c]
            if max_pos is not None and len(pos) > max_pos:
                pos = rng.choice(pos, max_pos, replace=False)
            neg = pool[yb != c]
        else:
            pos, neg = bank_sample(yb, c, pool, max_pos, neg_mode, rng, D.ni)
        if balance == "oversample" and len(pos) < len(neg):
            pos = np.concatenate([pos, rng.choice(pos, len(neg) - len(pos), replace=True)])
        idx = np.concatenate([pos, neg])
        if neg_mode == "random" and balance == "undersample":
            rng.shuffle(idx)                                   # as balanced_binary
        lab = (yb[idx] == c).astype(np.uint32)
        jobs.append(((tag, name), str(D.dir), source, b_idx[idx], lab, cfg, seed, checkpoints))
        info[name] = {"n_rows": int(len(idx)), "n_pos": int(lab.sum()), "n_neg": int((lab == 0).sum()),
                      "n_unique": int(len(np.unique(idx))),
                      "neg_class_counts": {int(k): int(v) for k, v in
                                           zip(*np.unique(yb[idx][lab == 0], return_counts=True))}}
    return jobs, info


def phase6_mc_idx(D, st, seed, per_class=10000):
    """Phase 6's multi-class sample: <= per_class rows per class of the fit set."""
    source, b_idx, yb = base_of(D, st)
    rng = np.random.default_rng(seed)
    pos = np.concatenate([rng.choice(np.flatnonzero(yb == c), min(per_class, int((yb == c).sum())), replace=False)
                          for c in np.unique(yb)])
    return source, b_idx[pos]


def mc_jobs(D, tag, cfg, seed, checkpoints, idx, source="fit"):
    y = D.y_fit if source == "fit" else D.y_smote
    enc = {c: i for i, c in enumerate(D.classes)}
    lab = np.array([enc[c] for c in y[idx]], dtype=np.uint32)
    return [((tag, "mc"), str(D.dir), source, idx, lab, cfg, seed, checkpoints)]


# ============================ scoring ============================

def votes(model, X):
    return tm_fast.class_votes(model, X).astype(np.int64)


def bank_votes(models, D, X):
    order = ["normal"] + [f"fam{c}" for c in D.fams]
    return np.stack([votes(models[n], X) for n in order], 1)          # (N, 1+F, 2)


def clause_stats(models):
    ms = [models] if "include" in models else list(models.values())     # one model, or {bank: model}
    tot = ne = lit = 0
    for m in ms:
        for inc in m["include"]:
            tot += inc.shape[0]
            k = inc.any(1)
            ne += int(k.sum())
            lit += int(inc[k].sum())
    return {"clauses": tot, "nonempty": ne, "nonempty_share": ne / max(tot, 1),
            "mean_literals": lit / max(ne, 1)}


METRIC_KEYS = ("pu_recall", "pu_precision", "pu_f1", "katk_f1", "J", "known_rej", "normal_fa", "auroc", "auprc",
               "pu_to_normal")


def open_metrics(vp, vnov, hp, hnov, y_val, ni, fams):
    known_f = float(precision_recall_fscore_support(y_val, vp, labels=list(fams), average="macro",
                                                    zero_division=0)[2])
    rec = float((hp == UNK).mean()) if len(hp) else float("nan")
    tp, fp = int((hp == UNK).sum()), int((vp == UNK).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    J = 0.0 if rec + known_f == 0 else 2 * rec * known_f / (rec + known_f)
    lab = np.r_[np.zeros(len(vnov)), np.ones(len(hnov))]
    sc = np.r_[vnov, hnov]
    ok = np.isfinite(sc).all() and len(hnov)
    return {"pu_recall": rec, "pu_precision": prec,
            "pu_f1": 0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec),
            "katk_f1": known_f, "J": J, "known_rej": float((vp == UNK).mean()),
            "pu_to_normal": float((hp == ni).mean()) if len(hp) else float("nan"),
            "normal_fa": float((vp[y_val == ni] != ni).mean()),
            "auroc": float(roc_auc_score(lab, sc)) if ok else float("nan"),
            "auprc": float(average_precision_score(lab, sc)) if ok else float("nan")}


def closed_f1(y, pred, classes):
    return float(precision_recall_fscore_support(y, pred, labels=list(classes), average="macro",
                                                 zero_division=0)[2])


def evaluate(kind, V_val, V_pu, T, D, mechs=("clipped", "unclipped", "zcal"), rules=None,
             archs=None, budgets=BUDGETS, V_train=None, alt_gates=False):
    """kind "banks": V (N, 1+F, 2) votes; "mc": V (N, K) votes over D.classes.
    V_pu: {dir: {"sel": V, "rep": V}}. Returns rows of metrics for every
    mechanism / architecture / rule / budget / direction / half, plus
    saturation, tie and gate statistics."""
    m = n51()
    ni, fams, y_val = D.ni, D.fams, D.y_val
    keys = [(t, h) for t in D.dirs for h in ("sel", "rep")]
    pus = [V_pu[t][h] for t, h in keys]
    if kind == "banks":
        own = [y_val == ni] + [y_val == c for c in fams]
        archs = archs or ["two_stage", "single_banks"]
        sat_v = float((np.abs(V_val) > T).any(axis=(1, 2)).mean())
    else:
        own = [y_val == c for c in D.classes]
        archs = ["single_mc"]
        sat_v = float((np.abs(V_val) > T).any(axis=1).mean())
    sat_pu = {f"{t}|{h}": float((np.abs(V) > T).reshape(len(V), -1).any(1).mean()) if len(V) else 0.0
              for (t, h), V in zip(keys, pus)}
    allm = m.mech_scores(V_val, pus, T, y_val, own)
    rows = []
    closed, class_ties = {}, {}
    for mech in mechs:
        vs, ps = allm[mech]
        rl = rules or (["global", "classcond", "margin"] + (["relmargin"] if mech == "unclipped" else []))
        for arch in archs:
            if arch == "two_stage":
                r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": list(fams),
                     "meta": {"normal_idx": ni, "unknown_label": UNK}}
                base = m.ev.Calibrated(r)
                closed[(mech, arch)] = closed_f1(y_val, base.predict("closed", vs[:, 0], vs[:, 1:], {})[0],
                                                 [ni] + list(fams))
                class_ties[(mech, arch)] = float(core.class_tie_rows(vs[:, 1:]).mean())
            else:
                cl = ([ni] + list(fams)) if arch == "single_banks" else D.classes
                closed[(mech, arch)] = closed_f1(y_val, np.asarray(cl)[vs.argmax(1)], cl)
                class_ties[(mech, arch)] = float(core.class_tie_rows(vs).mean())
            for rule in rl:
                rr = "margin" if rule == "relmargin" else rule
                if arch == "two_stage":
                    cal = (m.RelCal if rule == "relmargin" else m.ev.Calibrated)(r)
                else:
                    cl = ([ni] + list(fams)) if arch == "single_banks" else D.classes
                    cal = (m.RelSingle if rule == "relmargin" else m.ss.SingleStage)(cl, vs, y_val, UNK)
                for b in budgets:
                    thr = cal.calibrate(rr, b)
                    if not thr.get("feasible", True):      # revision 2: recorded, never used
                        for (t, h), P in zip(keys, ps):
                            rows.append({"mech": mech, "arch": arch, "rule": rule, "budget": b, "dir": t,
                                         "half": h, "closed_f1": closed[(mech, arch)], "feasible": False,
                                         "min_rejected": thr.get("min_rejected"), "kmax": thr.get("kmax"),
                                         **{k: float("nan") for k in METRIC_KEYS}})
                        continue
                    tie = {"thr_tied_val": thr.get("n_tied", 0), "thr_kmax": thr.get("kmax", 0),
                           "thr_rejected_val": thr.get("n_rejected", 0)}
                    if arch == "two_stage":
                        vp, vn = cal.predict(rr, vs[:, 0], vs[:, 1:], thr)
                    else:
                        vp, vn = cal.predict(rr, vs, thr)
                    for (t, h), P in zip(keys, ps):
                        if arch == "two_stage":
                            hp, hn = cal.predict(rr, P[:, 0], P[:, 1:], thr)
                            gate_normal = float((P[:, 0] >= cal.tau_b).mean())
                        else:
                            hp, hn = cal.predict(rr, P, thr)
                            gate_normal = float("nan")
                        rows.append({"mech": mech, "arch": arch, "rule": rule, "budget": b, "dir": t,
                                     "half": h, "closed_f1": closed[(mech, arch)], "feasible": True,
                                     "gate_accepts_pu": gate_normal,
                                     "sat_val": sat_v, "sat_pu": sat_pu[f"{t}|{h}"],
                                     "class_tie_val": class_ties[(mech, arch)], **tie,
                                     **open_metrics(vp, vn, hp, hn, y_val, ni, fams)})
    if alt_gates and kind == "banks":
        rows += gate_alternatives(allm, keys, D, budgets)
    return rows


# ---------------- Task 6.3: alternative rejection orderings (banks) ----------------

def _kth(nov_val, b):
    """Global threshold on validation novelty. Revision 2: at most
    floor(b * n) rows rejected, ties kept (was round() on jittered scores)."""
    if core.LEGACY:
        k = int(round(b * len(nov_val)))
        return float(np.sort(nov_val)[::-1][k]) if k > 0 else float(nov_val.max())
    return core.topk_threshold(nov_val, core.max_rejections(b, len(nov_val)))["theta"]


def gate_decide(order, vs, P, y_val, ni, fams, b, tau_b, ecdfs=None):
    """Decisions of the alternative orderings on validation (vs) and on P.
    Returns (vp, vn, hp, hn, accepted_by_gate(P))."""
    fams = np.asarray(fams)

    def parts(S):
        vb, vf = S[:, 0], S[:, 1:]
        best = fams[vf.argmax(1)]
        s_known = vf.max(1)
        base = np.where(vb >= tau_b, ni, best)
        return vb, vf, best, s_known, base

    def novelty(S):
        vb, vf, best, s_known, base = parts(S)
        if order == "reject_then_gate":            # novelty against every known class incl. Normal
            return -np.maximum(vb, s_known)
        if order == "independent":                 # attack novelty for every row, gate ignored
            return -s_known
        if order == "branch":                      # each branch judged against its own validation rows
            pa, pn = ecdfs
            return np.where(vb >= tau_b, 1.0 - pn(vb), 1.0 - pa(s_known))
        raise ValueError(order)
    vn, hn = novelty(vs), novelty(P)
    theta = _kth(vn, b)
    vp = np.where(vn > theta, UNK, parts(vs)[4])
    hp = np.where(hn > theta, UNK, parts(P)[4])
    return vp, vn, hp, hn, float((P[:, 0] >= tau_b).mean())


def gate_alternatives(allm, keys, D, budgets):
    m = n51()
    ni, fams, y_val = D.ni, D.fams, D.y_val
    rows = []
    for mech in ("clipped", "unclipped", "zcal"):
        vs, ps = allm[mech]
        r = {"vb": vs[:, 0], "vf": vs[:, 1:], "y_val": y_val, "families": list(fams),
             "meta": {"normal_idx": ni, "unknown_label": UNK}}
        cal = m.ev.Calibrated(r)
        tau_b = cal.tau_b
        acc = vs[:, 0] >= tau_b
        ecd = (m.ev.ecdf(vs[~acc, 1:].max(1)), m.ev.ecdf(vs[acc, 0]))
        for order in ("reject_then_gate", "independent", "branch", "combined"):
            for b in budgets:
                if order == "combined":
                    thr = cal.calibrate("combined", b)
                    vp, vn = cal.predict("combined", vs[:, 0], vs[:, 1:], thr)
                for (t, h), P in zip(keys, ps):
                    if order == "combined":
                        hp, hn = cal.predict("combined", P[:, 0], P[:, 1:], thr)
                        ga = float((P[:, 0] >= tau_b).mean())
                    else:
                        vp, vn, hp, hn, ga = gate_decide(order, vs, P, y_val, ni, fams, b, tau_b, ecd)
                    rows.append({"mech": mech, "arch": f"gate:{order}", "rule": order, "budget": b,
                                 "dir": t, "half": h, "closed_f1": float("nan"), "gate_accepts_pu": ga,
                                 "sat_val": float("nan"), "sat_pu": float("nan"),
                                 **open_metrics(vp, vn, hp, hn, y_val, ni, fams)})
    return rows


# ============================ trees ============================

def tree_rows(P_val, P_pu, classes, D, budgets=BUDGETS):
    """Phase 6's tree rules (global, margin on class probabilities), with
    the full metric set."""
    classes = np.asarray(classes)
    rng = np.random.default_rng(42)
    rows = []

    def parts(P):
        top = np.sort(P, 1)
        return top[:, -1], top[:, -1] - top[:, -2], classes[P.argmax(1)]
    vt, vm, va = parts(P_val)
    cf = closed_f1(D.y_val, va, D.classes)
    for rule in ("global", "margin"):
        nv = (-vt if rule == "global" else -vm).astype(np.float64)
        if core.LEGACY:
            nv = nv + rng.uniform(0, 1e-7, len(vt))
        for b in budgets:
            theta = _kth(nv, b)
            vp = np.where(nv > theta, UNK, va)
            for t in D.dirs:
                for h in ("sel", "rep"):
                    tt, mm, aa = parts(P_pu[t][h])
                    n = (-tt if rule == "global" else -mm).astype(np.float64)
                    if core.LEGACY:
                        n = n + np.random.default_rng(len(tt)).uniform(0, 1e-7, len(tt))
                    hp = np.where(n > theta, UNK, aa)
                    rows.append({"rule": rule, "budget": b, "dir": t, "half": h, "closed_f1": cf,
                                 "feasible": True, "thr_tied_val": int((nv == theta).sum()),
                                 "thr_kmax": core.max_rejections(b, len(nv)),
                                 "thr_rejected_val": int((nv > theta).sum()),
                                 "class_tie_val": float(core.class_tie_rows(P_val).mean()),
                                 **open_metrics(vp, nv, hp, n, D.y_val, D.ni, D.fams)})
    return rows


def score_of(rows, budget=SEL_BUDGET, half="sel", **filt):
    """Mean J over directions for the rows matching filt (selection score)."""
    sel = [r for r in rows if r["budget"] == budget and r["half"] == half
           and all(r.get(k) == v for k, v in filt.items())]
    return float(np.mean([r["J"] for r in sel])) if sel else float("nan")


def infeasible_combos(rows):
    """(mech, arch, rule) whose calibration is infeasible at any budget."""
    return {(r.get("mech"), r.get("arch"), r["rule"]) for r in rows if r.get("feasible") is False}


def best_decision(rows, budget=SEL_BUDGET, half="sel", archs=None):
    """Best (mech, arch, rule) by mean J on the selection half. Revision 2:
    decisions whose calibration is infeasible at any reported budget are not
    eligible."""
    bad = infeasible_combos(rows)
    combos = {(r["mech"], r["arch"], r["rule"]) for r in rows if (archs is None or r["arch"] in archs)
              and (r["mech"], r["arch"], r["rule"]) not in bad}
    scored = [(score_of(rows, budget, half, mech=a, arch=b, rule=c), (a, b, c)) for a, b, c in combos]
    scored = [s for s in scored if np.isfinite(s[0])]
    return max(scored) if scored else (float("nan"), None)


def summarise(rows, mech, arch, rule, half="rep"):
    """Mean over directions per budget of the main metrics."""
    out = {}
    for b in BUDGETS:
        sel = [r for r in rows if r["budget"] == b and r["half"] == half and r.get("mech") == mech
               and r.get("arch") == arch and r["rule"] == rule]
        out[str(b)] = {k: float(np.nanmean([r[k] for r in sel])) for k in
                       ("pu_recall", "pu_precision", "pu_f1", "katk_f1", "J", "closed_f1", "known_rej",
                        "normal_fa", "auroc", "auprc", "gate_accepts_pu", "sat_val")
                       if sel and k in sel[0]}
    return out
