"""
TM implementation audit, Task 2: controlled synthetic Boolean problems.

Closed-set rules (features iid Bernoulli(0.5); separate train / test draws):
  and        y = x1 AND x2
  or         y = x1 OR x2
  xor        y = x1 XOR x2
  xnor       y = NOT (x1 XOR x2)
  dnf        y = (x1 AND NOT x2) OR (x3 AND x4)          (the professor's example)
  negated    y = NOT x1 AND NOT x3
  multiclass y = 2*x1 + x2 (4 classes: NOT x1 AND NOT x2, ..., x1 AND x2)
  irrelevant dnf with 60 features (56 irrelevant)
  noise10    dnf with 10% of TRAINING labels flipped (test labels clean)

For each rule and seed (7, 42, 99, 1234, 2024), one tmu run of EPOCHS epochs
(checkpoints of the same run), recording per epoch: train / test accuracy
(native tmu predict), native-vs-custom agreement on test (clause outputs,
votes, labels), number of non-empty clauses. After the last epoch the
clauses of seed 42 are printed as literal conjunctions and checked for the
rule's terms (a positive-polarity clause of the positive class "recovers" a
term if its included literals are exactly that term's literals).

Also run once with Phase 6's default shape (1 epoch) to show what a single
pass learns.

Open-set check: 5 pattern families, family k sets its signature bits
(2k, 2k+1) to 1 and no other family's signature is complete. Families 0-3
are known; family 4 is withheld. A multi-class TM and one-vs-rest banks are
trained on the known families; thresholds are calibrated on known validation
rows (1/5/10%) with Phase 6's code (24 SingleStage, 18 Calibrated), and the
decisions are recomputed independently from the raw votes with the
mathematical definition (reject iff novelty > theta, theta = the k-th
largest validation novelty, k = round(beta n)); any disagreement is counted.

Writes ~/tm_scratch/audit/task2_synthetic.json
"""
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tm_fast  # noqa: E402

OUT = Path.home() / "tm_scratch" / "audit"
SEEDS = [7, 42, 99, 1234, 2024]
EPOCHS = 20
N_TRAIN, N_TEST = 5000, 5000
CFG = {"clauses": 20, "T": 10, "s": 3.0}

RULES = {
    "and":        (12, lambda X: X[:, 0] & X[:, 1], [[(0, 1), (1, 1)]]),
    "or":         (12, lambda X: X[:, 0] | X[:, 1], [[(0, 1)], [(1, 1)]]),
    "xor":        (12, lambda X: X[:, 0] ^ X[:, 1], [[(0, 1), (1, 0)], [(0, 0), (1, 1)]]),
    "xnor":       (12, lambda X: 1 - (X[:, 0] ^ X[:, 1]), [[(0, 1), (1, 1)], [(0, 0), (1, 0)]]),
    "dnf":        (12, lambda X: (X[:, 0] & (1 - X[:, 1])) | (X[:, 2] & X[:, 3]),
                   [[(0, 1), (1, 0)], [(2, 1), (3, 1)]]),
    "negated":    (12, lambda X: (1 - X[:, 0]) & (1 - X[:, 2]), [[(0, 0), (2, 0)]]),
    "multiclass": (12, lambda X: 2 * X[:, 0] + X[:, 1], None),          # 4 classes
    "irrelevant": (60, lambda X: (X[:, 0] & (1 - X[:, 1])) | (X[:, 2] & X[:, 3]),
                   [[(0, 1), (1, 0)], [(2, 1), (3, 1)]]),
    "noise10":    (12, lambda X: (X[:, 0] & (1 - X[:, 1])) | (X[:, 2] & X[:, 3]),
                   [[(0, 1), (1, 0)], [(2, 1), (3, 1)]]),
}


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make(rule, seed):
    F, f, _ = RULES[rule]
    rng = np.random.default_rng(seed + 1000)
    Xtr = rng.integers(0, 2, (N_TRAIN, F)).astype(np.uint32)
    Xte = rng.integers(0, 2, (N_TEST, F)).astype(np.uint32)
    ytr, yte = f(Xtr).astype(np.uint32), f(Xte).astype(np.uint32)
    if rule == "noise10":
        flip = rng.random(N_TRAIN) < 0.10
        ytr = np.where(flip, 1 - ytr, ytr).astype(np.uint32)
    return Xtr, ytr, Xte, yte


def clause_text(inc, F):
    lits = [f"x{k+1}" for k in np.flatnonzero(inc[:F])] + [f"NOT x{k+1}" for k in np.flatnonzero(inc[F:])]
    return " AND ".join(lits) if lits else "(empty)"


def term_set(term, F):
    return {k if v == 1 else F + k for k, v in term}


def native_check(tm, X):
    """Counts of native-vs-custom mismatches on X (clauses, votes, labels)."""
    m = tm_fast.extract_tm(tm)
    enc = tm.clause_banks[0].prepare_X(X)
    bad_c, bad_v = 0, 0
    cv = tm_fast.class_votes(m, X).astype(np.int64)
    for i in range(tm.number_of_classes):
        cb = tm.clause_banks[i]
        cb.incremental_clause_evaluation_initialized = False
        o = np.array([np.asarray(cb.calculate_clause_outputs_predict(enc, e)).copy() for e in range(len(X))]) > 0
        bad_c += int((o != tm_fast.clause_outputs(m, X, i)).sum())
        bad_v += int((o.astype(np.int64) @ np.asarray(tm.weight_banks[i].get_weights(), np.int64) != cv[:, i]).sum())
    bad_l = int((tm.predict(X) != tm_fast.class_sums(m, X).argmax(1)).sum())
    return bad_c, bad_v, bad_l, m


def run_closed(job):
    from tmu.tsetlin_machine import TMClassifier
    rule, seed, cfg, epochs = job
    Xtr, ytr, Xte, yte = make(rule, seed)
    np.random.seed(seed)
    tm = TMClassifier(cfg["clauses"], cfg["T"], cfg["s"])
    curve = []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        tm.fit(Xtr, ytr)
        dt = time.perf_counter() - t0
        bc, bv, bl, m = native_check(tm, Xte[:1000])
        curve.append({"epoch": ep, "train_acc": float((tm.predict(Xtr) == ytr).mean()),
                      "test_acc": float((tm.predict(Xte) == yte).mean()),
                      "fit_s": dt, "mismatch_clauses": bc, "mismatch_votes": bv, "mismatch_labels": bl,
                      "nonempty": int(sum(inc.any(1).sum() for inc in m["include"]))})
    F = Xtr.shape[1]
    m = tm_fast.extract_tm(tm)
    terms = RULES[rule][2]
    rec = None
    clauses = None
    if terms is not None:
        inc1 = m["include"][1][: cfg["clauses"] // 2]           # positive polarity, class 1
        sets = [set(np.flatnonzero(c)) for c in inc1 if c.any()]
        fires_all = tm_fast.clause_outputs(m, Xte, 1)[:, : cfg["clauses"] // 2]
        nonempty = inc1.any(1)
        sound = (~fires_all[yte == 0]).all(0) & nonempty        # never fires on a negative row
        rec = {" AND ".join((f"x{k+1}" if v else f"NOT x{k+1}") for k, v in t):
               {"exact": int(sum(s == term_set(t, F) for s in sets)),
                "contains_term": int(sum(term_set(t, F) <= s for s in sets))} for t in terms}
        rec["_sound_positive_clauses"] = f"{int(sound.sum())}/{int(nonempty.sum())}"
        # union of the sound clauses reproduces the rule on test?
        rec["_union_of_sound_equals_rule"] = bool(((fires_all[:, sound].any(1)) == (yte == 1)).all())
        # clauses as text, by how often they fire on positive test rows
        fires = tm_fast.clause_outputs(m, Xte, 1)[:, : cfg["clauses"] // 2]
        order = np.argsort(-fires[yte == 1].mean(0))
        clauses = [{"clause": clause_text(inc1[j], F), "fires_pos": float(fires[yte == 1, j].mean()),
                    "fires_neg": float(fires[yte == 0, j].mean())} for j in order[:8]]
    elif rule == "multiclass":
        clauses = {}
        for c in range(4):
            inc = m["include"][c][: cfg["clauses"] // 2]
            fires = tm_fast.clause_outputs(m, Xte, c)[:, : cfg["clauses"] // 2]
            order = np.argsort(-fires[yte == c].mean(0))
            clauses[c] = [clause_text(inc[j], F) for j in order[:4]]
    return {"rule": rule, "seed": seed, "cfg": cfg, "curve": curve, "terms_recovered": rec,
            "top_clauses": clauses, "bayes_test_acc": 1.0}


# ---------------- open set ----------------

N_FAM, SIG = 5, 2


def open_data(seed, n_per=2000, F=16):
    rng = np.random.default_rng(seed + 5000)
    X, y = [], []
    for k in range(N_FAM):
        rows = []
        while len(rows) < n_per:
            x = rng.integers(0, 2, F)
            for j in range(N_FAM):                  # break every other signature
                if j != k and x[2 * j] and x[2 * j + 1]:
                    x[2 * j + rng.integers(0, 2)] = 0
            x[2 * k] = x[2 * k + 1] = 1
            rows.append(x)
        X.append(np.array(rows))
        y.append(np.full(n_per, k))
    return np.concatenate(X).astype(np.uint32), np.concatenate(y)


def run_open(job):
    from tmu.tsetlin_machine import TMClassifier
    seed, epochs, variant = job
    ss = _load("ss", "24_single_stage.py")
    n51 = _load("n51", "51_nested_inner.py")
    X, y = open_data(seed)
    if variant == "overlap":
        # the withheld family is replaced by rows that complete the
        # signatures of known families 0 AND 1 at once: a new combination of
        # known evidence rather than new evidence
        u = y == N_FAM - 1
        X[u] = X[np.flatnonzero(y == 0)[: u.sum()]]
        X[u, 2] = X[u, 3] = 1
        X[u, 2 * (N_FAM - 1)] = 0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    known = y < N_FAM - 1
    tr = known & (np.arange(len(y)) % 2 == 0)
    va = known & (np.arange(len(y)) % 2 == 1)
    un = ~known
    np.random.seed(seed)
    tm = TMClassifier(40, 15, 3.0)
    for _ in range(epochs):
        tm.fit(X[tr], y[tr].astype(np.uint32))
    tm_fast.verify_against_tmu(tm, X[va][:500], n=500)
    m = tm_fast.extract_tm(tm)
    T = m["T"]
    out = {"seed": seed, "variant": variant, "closed_val_acc": float((tm.predict(X[va]) == y[va]).mean()), "rows": []}
    classes = list(range(N_FAM - 1))
    for mech in ("clipped", "unclipped"):
        Vv = tm_fast.class_votes(m, X[va]).astype(np.float64)
        Vu = tm_fast.class_votes(m, X[un]).astype(np.float64)
        if mech == "clipped":
            Vv, Vu = np.clip(Vv, -T, T), np.clip(Vu, -T, T)
        Vv, Vu = n51.jit(Vv, 1), n51.jit(Vu, 2)
        sg = ss.SingleStage(classes, Vv, y[va], 99)
        for rule in ("global", "margin", "classcond"):
            for b in (0.01, 0.05, 0.10):
                thr = sg.calibrate(rule, b)
                vp, vn = sg.predict(rule, Vv, thr)
                up, unov = sg.predict(rule, Vu, thr)
                # independent recomputation from the definition
                def novelty(V):
                    top = np.sort(V, 1)
                    if rule == "global":
                        return -top[:, -1]
                    if rule == "margin":
                        return -(top[:, -1] - top[:, -2])
                    return np.asarray(thr["tau"])[V.argmax(1)] - top[:, -1]
                nv_, nu_ = novelty(Vv), novelty(Vu)
                if rule == "classcond":
                    theta = 0.0
                else:
                    k = int(round(b * len(nv_)))
                    theta = np.sort(nv_)[::-1][k] if k > 0 else nv_.max()
                ind_v = np.where(nv_ > theta, 99, np.asarray(classes)[Vv.argmax(1)])
                ind_u = np.where(nu_ > theta, 99, np.asarray(classes)[Vu.argmax(1)])
                from sklearn.metrics import roc_auc_score
                auroc = roc_auc_score(np.r_[np.zeros(len(nv_)), np.ones(len(nu_))], np.r_[vn, unov])
                out["rows"].append({
                    "mech": mech, "rule": rule, "budget": b,
                    "val_reject": float((vp == 99).mean()), "unknown_recall": float((up == 99).mean()),
                    "auroc": float(auroc),
                    "mismatch_vs_definition": int((ind_v != vp).sum() + (ind_u != up).sum()),
                    "theta": float(theta), "saturated_val": float((np.abs(tm_fast.class_votes(m, X[va])) > T).any(1).mean())})
    return out


def main():
    jobs = [(r, s, CFG, EPOCHS) for r in RULES for s in SEEDS]
    jobs += [(r, s, {"clauses": 100, "T": 25, "s": 5.0}, 1) for r in ("dnf", "xor", "multiclass") for s in SEEDS]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(7, maxtasksperchild=1) as pool:
        closed = pool.map(run_closed, jobs, chunksize=1)
        opn = pool.map(run_open, [(s, 10, v) for v in ("new_signature", "overlap") for s in SEEDS], chunksize=1)
    print(f"done in {time.perf_counter()-t0:.0f}s")
    res = {"closed": closed, "open": opn, "cfg": CFG, "epochs": EPOCHS, "n_train": N_TRAIN, "n_test": N_TEST}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "task2_synthetic.json", "w"), indent=1, default=float)
    # summary
    for r in RULES:
        rows = [c for c in closed if c["rule"] == r and c["cfg"] == CFG]
        acc = np.array([[e["test_acc"] for e in c["curve"]] for c in rows])
        mm = sum(e["mismatch_clauses"] + e["mismatch_votes"] + e["mismatch_labels"] for c in rows for e in c["curve"])
        rec = [c["terms_recovered"] for c in rows]
        print(f"{r:10s} test acc ep1 {acc[:,0].mean():.3f} ep5 {acc[:,4].mean():.3f} ep20 {acc[:,-1].mean():.3f}"
              f" ±{acc[:,-1].std():.3f}  native≠custom {mm}  terms {rec[1]}")
    for c in closed:
        if c["cfg"] != CFG and c["seed"] == 42:
            print("phase6-shape 1 epoch", c["rule"], c["curve"][0]["test_acc"])
    for o in opn:
        print("open", o["variant"], "seed", o["seed"], "closed acc", round(o["closed_val_acc"], 3),
              "mismatch", sum(r["mismatch_vs_definition"] for r in o["rows"]),
              [(r["mech"][0], r["rule"][:2], r["budget"], round(r["val_reject"], 3), round(r["unknown_recall"], 3))
               for r in o["rows"] if r["budget"] == 0.05])


if __name__ == "__main__":
    main()
