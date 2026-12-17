"""
Regression tests from the TM implementation audit (TM_IMPLEMENTATION_AUDIT.md).

Run from paper 3/:   python -m pytest -q tests/test_tm_audit.py

Sections
  A  inference: tm_fast and tm_reference against native tmu (Task 1)
  B  serialisation round trips (Task 9)
  C  decision rules on hand-built score matrices (Tasks 6.2 and 7)
  D  score mechanisms (Task 7)
  E  seeding (Task 8)
"""
import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import tm_fast  # noqa: E402
import tm_reference as R  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def n51():
    return _load("n51_test", "51_nested_inner.py")


def rule_data(n=4000, F=24, seed=0, n_classes=2):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (n, F)).astype(np.uint32)
    y = ((X[:, 0] & (1 - X[:, 1])) | (X[:, 2] & X[:, 3])).astype(np.uint32)
    if n_classes == 3:
        y = y + ((X[:, 4] & X[:, 5]) & (1 - y)) * 2
    return X, y.astype(np.uint32)


def train(X, y, clauses=40, T=15, s=3.0, epochs=4, weighted=False, seed=1):
    from tmu.tsetlin_machine import TMClassifier
    np.random.seed(seed)
    tm = TMClassifier(clauses, T, s, weighted_clauses=weighted)
    for _ in range(epochs):
        tm.fit(X, y)
    return tm


def native(tm, X):
    enc = tm.clause_banks[0].prepare_X(np.ascontiguousarray(X, dtype=np.uint32))
    outs, votes = [], []
    for i in range(tm.number_of_classes):
        cb = tm.clause_banks[i]
        cb.incremental_clause_evaluation_initialized = False
        o = np.array([np.asarray(cb.calculate_clause_outputs_predict(enc, e)).copy() for e in range(len(X))])
        outs.append(o > 0)
        votes.append(o.astype(np.int64) @ np.asarray(tm.weight_banks[i].get_weights(), np.int64))
    return outs, np.stack(votes, 1)


# ---------------------------------------------------------------- A inference

@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_custom_and_reference_match_native(weighted, n_classes):
    X, y = rule_data(n_classes=n_classes)
    tm = train(X, y, weighted=weighted)
    m = tm_fast.extract_tm(tm)
    ref = R.extract(tm)
    Xe = X[:800]
    outs, nv = native(tm, Xe)
    for i in range(tm.number_of_classes):
        assert (tm_fast.clause_outputs(m, Xe, i) == outs[i]).all()
        assert (R.clause_outputs(ref, Xe, i) == outs[i]).all()
        assert (m["include"][i] == ref["include"][i]).all()
        assert (m["weights"][i] == np.asarray(tm.weight_banks[i].get_weights())).all()
        assert R.accessor_check(tm, i) == (0, 0)
    T = m["T"]
    assert (tm_fast.class_votes(m, Xe) == nv).all()
    assert (R.votes(ref, Xe) == nv).all()
    assert (tm_fast.class_sums(m, Xe) == np.clip(nv, -T, T)).all()
    assert (tm_fast.class_sums(m, Xe).argmax(1) == tm.predict(Xe)).all()
    tm_fast.verify_against_tmu(tm, Xe, n=len(Xe))


def test_literal_order():
    assert R.literal_order_check(24) == 0
    assert R.literal_order_check(64) == 0       # exactly two 32-bit chunks
    assert R.literal_order_check(65) == 0       # one bit into a third chunk


def test_empty_clause_never_fires():
    X, y = rule_data()
    tm = train(X, y, epochs=1)
    m = tm_fast.extract_tm(tm)
    m["include"][1][0, :] = False                  # force clause 0 of class 1 empty
    assert not tm_fast.clause_outputs(m, X[:50], 1)[:, 0].any()
    ref = {"T": m["T"], "include": m["include"], "weights": m["weights"]}
    assert not R.clause_outputs(ref, X[:50], 1)[:, 0].any()


def test_polarity_unweighted():
    X, y = rule_data()
    tm = train(X, y, clauses=40)
    for w in tm_fast.extract_tm(tm)["weights"]:
        assert (w[:20] == 1).all() and (w[20:] == -1).all()


def test_weighted_weights_keep_sign_and_are_signed():
    X, y = rule_data()
    tm = train(X, y, clauses=40, weighted=True, epochs=6)
    for w in tm_fast.extract_tm(tm)["weights"]:
        assert (w[:20] >= 1).all() and (w[20:] <= -1).all()
        assert np.abs(w).max() > 1                  # weights actually learned


def test_verify_detects_a_corrupted_model():
    X, y = rule_data()
    tm = train(X, y)
    m = tm_fast.extract_tm(tm)
    bad = {**m, "weights": [w.copy() for w in m["weights"]], "include": [i.copy() for i in m["include"]]}
    j = int(np.flatnonzero(bad["include"][1].any(1))[0])
    bad["include"][1][j] = ~bad["include"][1][j]
    _, nv = native(tm, X[:500])
    assert (tm_fast.class_votes(bad, X[:500]) != nv).any()


# ---------------------------------------------------------------- B serialisation

def test_save_load_roundtrip(tmp_path):
    X, y = rule_data(n_classes=3)
    tm = train(X, y, weighted=True)
    m = tm_fast.extract_tm(tm)
    p = tmp_path / "m.npz"
    tm_fast.save_model(m, p)
    m2 = tm_fast.load_model(p)
    assert m2["T"] == m["T"] and m2["n_features"] == m["n_features"]
    for a, b in zip(m["include"], m2["include"]):
        assert (a == b).all()
    for a, b in zip(m["weights"], m2["weights"]):
        assert (a == b).all() and b.dtype.kind == "i"
    assert (tm_fast.class_votes(m, X) == tm_fast.class_votes(m2, X)).all()


def test_compact_size_format_keeps_weights(n51):
    """Phase 6 sizes models through 51.tm_compact; its weights must round-trip,
    including weighted clauses whose |w| can exceed 127 (int8)."""
    X, y = rule_data()
    tm = train(X, y, weighted=True)
    m = tm_fast.extract_tm(tm)
    m["weights"][0][0] = 300                        # beyond int8
    m["weights"][1][-1] = -300
    for (packed, w), inc, wt in zip(n51.tm_compact([m])[0][1], m["include"], m["weights"]):
        assert (w.astype(np.int64) == wt[inc.any(1)]).all()
        assert (np.unpackbits(packed, axis=1)[:, :inc.shape[1]].astype(bool) == inc[inc.any(1)]).all()


def test_fresh_process_reload(tmp_path):
    X, y = rule_data(n_classes=3)
    tm = train(X, y)
    m = tm_fast.extract_tm(tm)
    p = tmp_path / "m.npz"
    tm_fast.save_model(m, p)
    np.save(tmp_path / "X.npy", X[:300])
    code = (f"import sys,numpy as np; sys.path.insert(0, {str(SCRIPTS)!r}); import tm_fast;"
            f"m=tm_fast.load_model({str(p)!r}); X=np.load({str(tmp_path / 'X.npy')!r});"
            f"np.save({str(tmp_path / 'v.npy')!r}, tm_fast.class_votes(m, X))")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert (np.load(tmp_path / "v.npy") == tm_fast.class_votes(m, X[:300])).all()


# ---------------------------------------------------------------- C decisions

UNK = 99


def two_stage_r(ev, vb, vf, y, fams=(1, 2), ni=0):
    return ev.Calibrated({"vb": np.asarray(vb, float), "vf": np.asarray(vf, float), "y_val": np.asarray(y),
                          "families": list(fams), "meta": {"normal_idx": ni, "unknown_label": UNK}})


def test_two_stage_gate_and_unknown_order(n51):
    ev = n51.ev
    # validation: 100 Normal rows (high normality), 100 attack rows of each family
    rng = np.random.default_rng(0)
    vb = np.r_[rng.uniform(50, 60, 100), rng.uniform(-60, -50, 200)]
    vf = np.zeros((300, 2))
    vf[100:200] = np.c_[rng.uniform(20, 30, 100), rng.uniform(-30, -20, 100)]
    vf[200:] = np.c_[rng.uniform(-30, -20, 100), rng.uniform(20, 30, 100)]
    vf[:100] = rng.uniform(-30, -20, (100, 2))
    y = np.r_[np.zeros(100), np.ones(100), np.full(100, 2)].astype(int)
    cal = two_stage_r(ev, vb, vf, y)
    # revision 2: tau_b admits at most floor(1% of 200) = 2 known attacks as Normal
    assert ((vb[100:] >= cal.tau_b).sum()) <= 2 and (vb[:100] >= cal.tau_b).all()
    thr = cal.calibrate("global", 0.10)
    vp, _ = cal.predict("global", vb, vf, thr)
    assert (vp == UNK).sum() == 30                       # floor(0.10 * 300), all from gated rows
    assert ((vp == UNK) & (vb >= cal.tau_b)).sum() == 0
    # a test row that the gate accepts as Normal stays Normal however novel
    b = np.array([55.0, -55.0, -55.0])
    f = np.array([[-1000.0, -1000.0], [-1000.0, -1000.0], [25.0, -25.0]])
    p, nov = cal.predict("global", b, f, thr)
    assert p[0] == 0 and p[1] == UNK and p[2] == 1
    assert nov[0] < nov[2] < nov[1]                      # ungated rows ranked least novel


def test_two_stage_margin_and_classcond(n51):
    ev = n51.ev
    vb = np.r_[np.full(10, 50.0), np.full(40, -50.0)]
    vf = np.zeros((50, 2))
    vf[10:30] = np.c_[np.linspace(10, 29, 20), np.zeros(20)]
    vf[30:] = np.c_[np.zeros(20), np.linspace(10, 29, 20)]
    y = np.r_[np.zeros(10), np.ones(20), np.full(20, 2)].astype(int)
    cal = two_stage_r(ev, vb + np.arange(50) * 1e-4, vf, y)
    thr = cal.calibrate("margin", 0.10)
    vp, nov = cal.predict("margin", vb, vf, thr)
    # budget floor(0.10 * 50) = 5, but margins tie in pairs (10,10,11,11,12,12):
    # the threshold lands on the tied 12s and the strict ">" keeps BOTH, so
    # ties never push rejection over budget (4 rejected; revision 2 has no
    # jitter, so this is the default behaviour and the tie is reported).
    assert (vp == UNK).sum() == 4 and thr["n_rejected"] == 4 and thr["n_tied"] == 2
    assert set(np.flatnonzero(vp == UNK)) == {10, 11, 30, 31}
    thr = cal.calibrate("classcond", 0.10)
    tau = thr["tau_k"]
    vp, _ = cal.predict("classcond", vb, vf, thr)
    own = vf.max(1)
    best = np.array([1, 2])[vf.argmax(1)]
    expect = (vb < cal.tau_b) & (np.array([tau[c] for c in best]) - own > 0)
    assert ((vp == UNK) == expect).all()
    assert expect.sum() <= 5 and thr["feasible"]


def test_combined_rule(n51):
    ev = n51.ev
    rng = np.random.default_rng(1)
    vb = np.r_[rng.normal(50, 5, 200), rng.normal(-50, 5, 200)]
    vf = np.c_[np.r_[rng.normal(-20, 5, 200), rng.normal(30, 5, 200)], rng.normal(-20, 5, 400)]
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    cal = two_stage_r(ev, vb, vf, y, fams=(1, 3))
    thr = cal.calibrate("combined", 0.05)
    p, nov = cal.predict("combined", vb, vf, thr)
    pb, pa = cal.pB(vb), cal.pA(vf.max(1))
    assert ((p == UNK) == (1 - np.maximum(pb, pa) > thr["theta"])).all()
    assert ((p == 0) == ((pb >= pa) & ~(p == UNK))).all()
    assert abs((p == UNK).mean() - 0.05) <= 0.02


def test_single_stage_rules(n51):
    ss = n51.ss
    rng = np.random.default_rng(2)
    classes = [0, 1, 2]
    s = rng.normal(0, 1, (600, 3))
    y = np.repeat(classes, 200)
    s[np.arange(600), np.searchsorted(classes, y)] += 5 + np.arange(600) * 1e-6
    sg = ss.SingleStage(classes, s, y, UNK)
    for rule in ("global", "margin", "classcond"):
        thr = sg.calibrate(rule, 0.05)
        p, nov = sg.predict(rule, s, thr)
        assert 0.04 <= (p == UNK).mean() <= 0.05, rule
        # lower confidence -> more novel
        t1 = np.sort(s, 1)[:, -1]
        if rule == "global":
            assert np.allclose(nov, -t1)
    thr = sg.calibrate("global", 0.05)
    p, _ = sg.predict("global", s, thr)
    assert (p == UNK).sum() == round(0.05 * 600)        # exact with distinct scores
    # labels map through `classes`, not column position
    sg2 = ss.SingleStage([10, 20, 30], s, np.array([10, 20, 30])[np.searchsorted(classes, y)], UNK)
    p2, _ = sg2.predict("global", s, sg2.calibrate("global", 0.0))
    assert set(np.unique(p2)) <= {10, 20, 30}


def test_relmargin(n51):
    s = np.array([[10.0, 4.0, -3.0], [2.0, 1.0, 0.0]])
    sg = n51.RelSingle([0, 1, 2], s, np.array([0, 1]), UNK)
    _, m, _, _ = sg.parts(s)
    assert np.allclose(m, [(10 - 4) / (10 + 4 + 1), (2 - 1) / (2 + 1 + 1)])


def test_constant_scores_and_ties(n51):
    """Constant scores: no row is strictly above the threshold, so nothing is
    rejected; all 100 rows are reported as tied at the threshold. (Phase 6's
    jitter instead rejected 10 rows chosen by the random draw.)"""
    ss = n51.ss
    s = np.zeros((100, 2))
    y = np.repeat([0, 1], 50)
    sg = ss.SingleStage([0, 1], s, y, UNK)
    thr = sg.calibrate("global", 0.1)
    p, _ = sg.predict("global", s, thr)
    assert (p == UNK).sum() == 0 and thr["n_tied"] == 100 and thr["kmax"] == 10
    assert (p == 0).all()                                # class tie -> lowest column
    sj = n51.jit(s, 1)                                   # legacy: the jitter picks 10 rows at random
    sg = n51.ss.SingleStageLegacy([0, 1], sj, y, UNK)
    p, _ = sg.predict("global", sj, sg.calibrate("global", 0.1))
    assert (p == UNK).sum() == 10


def test_classcond_small_class_uses_pooled(n51):
    ss = n51.ss
    rng = np.random.default_rng(3)
    s = rng.normal(0, 1, (205, 2))
    y = np.r_[np.zeros(200), np.ones(5)].astype(int)
    sg = ss.SingleStage([0, 1], s, y, UNK)
    thr = sg.calibrate("classcond", 0.05)
    assert thr["tau"][1] == pytest.approx(np.quantile(s[:, 1], thr["q"]))


def _classcond_infeasible_case():
    """Class 1's own validation rows all score about 10; 100 class-0 rows
    have their (low) maximum in column 1. At q = 0, tau_1 is about 10, so
    every one of those rows is already rejected: no quantile meets 5%."""
    s = np.r_[np.c_[np.full(100, 0.0), np.full(100, 10.0) + np.arange(100) * 1e-3],
              np.c_[np.full(100, -5.0), np.full(100, -1.0)],
              np.c_[np.full(100, 8.0) + np.arange(100) * 1e-3, np.full(100, -9.0)]]
    y = np.r_[np.ones(100), np.zeros(200)].astype(int)
    return s, y


def test_classcond_budget_infeasible_single_stage_legacy_and_corrected(n51):
    """Audit issue A2. LEGACY (SingleStageLegacy, Phases 4-6): the bisection
    returns an over-budget threshold without flagging it when q = 0 already
    rejects more than beta. CORRECTED (SingleStage = SingleStageV2): the same
    case is reported infeasible and cannot be used for prediction."""
    s, y = _classcond_infeasible_case()
    sg = n51.ss.SingleStageLegacy([0, 1], s, y, UNK)
    thr = sg.calibrate("classcond", 0.05)
    p, _ = sg.predict("classcond", s, thr)
    assert thr["q"] < 1e-9 and (p == UNK).mean() > 0.30   # the original defect, pinned down
    sg = n51.ss.SingleStage([0, 1], s, y, UNK)
    for b in (0.01, 0.05, 0.10):
        thr = sg.calibrate("classcond", b)
        assert thr["feasible"] is False and thr["min_rejected"] > thr["kmax"] == int(b * 300)
        with pytest.raises(n51.core.InfeasibleCalibration):
            sg.predict("classcond", s, thr)
    for rule in ("global", "margin"):                     # always feasible, strict budget
        thr = sg.calibrate(rule, 0.05)
        p, _ = sg.predict(rule, s, thr)
        assert thr["feasible"] and (p == UNK).sum() == thr["n_rejected"] <= 15


def test_classcond_budget_infeasible_two_stage_legacy_and_corrected(n51):
    s, y = _classcond_infeasible_case()
    ni = 2
    fam = np.where(np.arange(300) < 100, 1, np.where(np.arange(300) < 200, ni, 3))
    up = -10.0 + np.arange(100) * 1e-3                    # attack rows: 99% fall below tau_b
    vb = np.r_[up, np.full(100, -20.0), up]               # Normal rows: all pass the gate to stage 2
    vf = np.c_[s[:, 1], s[:, 0]]                          # columns: families 1 and 3
    r = {"vb": vb, "vf": vf, "y_val": fam, "families": [1, 3],
         "meta": {"normal_idx": ni, "unknown_label": UNK}}
    cal = n51.ev.CalibratedLegacy(r)
    thr = cal.calibrate("classcond", 0.05)
    p, _ = cal.predict("classcond", vb, vf, thr)
    assert (p == UNK).mean() > 0.30                       # legacy: over budget, unflagged
    cal = n51.ev.Calibrated(r)                            # corrected default
    thr = cal.calibrate("classcond", 0.05)
    assert thr["feasible"] is False and thr["min_rejected"] > thr["kmax"]
    with pytest.raises(n51.core.InfeasibleCalibration):
        cal.predict("classcond", vb, vf, thr)


def test_tree_eval_exact_budget(n51):
    rng = np.random.default_rng(4)
    P = rng.dirichlet(np.ones(3), 1000)
    y = np.array([0, 1, 2])[P.argmax(1)]
    rows = n51.tree_eval(P, [P[:50]], [0, 1, 2], [("a", "b")], y, [1, 2], 0)
    for r in rows:
        assert abs(r["known_rej"] - r["budget"]) <= 1e-3


def test_auroc_direction():
    from sklearn.metrics import roc_auc_score
    top_known = np.r_[np.full(50, 10.0), np.full(50, 2.0)]   # unknowns get lower support
    is_unk = np.r_[np.zeros(50), np.ones(50)]
    assert roc_auc_score(is_unk, -top_known) == 1.0


# ---------------------------------------------------------------- D score mechanisms

def test_mech_scores(n51):
    """Revision 2: the original scores, exactly (no perturbation)."""
    V = np.array([[[0, 30], [10, 0]], [[50, -5], [0, 40]], [[3, 3], [-60, 2]]], float)   # (N, K=2, 2)
    out = n51.mech_scores(V, [V], 20, np.array([0, 1, 1]), [np.array([1, 0, 0], bool), np.array([0, 1, 1], bool)])
    assert (out["clipped"][0] == [[20, -10], [-25, 20], [0, 22]]).all()
    assert (out["unclipped"][0] == [[30, -10], [-55, 40], [0, 62]]).all()
    z = out["zcal"][0]
    assert np.isfinite(z).all()
    leg = n51.mech_scores_legacy(V, [V], 20, np.array([0, 1, 1]),
                                 [np.array([1, 0, 0], bool), np.array([0, 1, 1], bool)])
    assert not (leg["clipped"][0] == out["clipped"][0]).all()          # legacy perturbs


def test_mc_clip_is_per_class(n51):
    V = np.array([[100.0, -100.0, 5.0]])
    out = n51.mech_scores(V, [V], 50, np.array([0]), [np.ones(1, bool)] * 3)
    assert (out["clipped"][0] == [[50, -50, 5]]).all()


def test_active_weight_zero_guard():
    m = {"T": 5, "include": [np.zeros((4, 6), bool)], "weights": [np.array([1, 1, -1, -1])]}
    assert tm_fast.active_weight(m)[0] == 0.0           # callers must guard the division


# ---------------------------------------------------------------- E seeding

def _train_in_fresh_process(seed, tmp_path, tag):
    X, y = rule_data(n=1500)
    np.save(tmp_path / "X.npy", X)
    np.save(tmp_path / "y.npy", y)
    code = (f"import sys,numpy as np; sys.path.insert(0, {str(SCRIPTS)!r}); import tm_fast;"
            f"from tmu.tsetlin_machine import TMClassifier; np.random.seed({seed});"
            f"X=np.load({str(tmp_path / 'X.npy')!r}); y=np.load({str(tmp_path / 'y.npy')!r});"
            f"tm=TMClassifier(30, 10, 3.0); tm.fit(X, y); tm.fit(X, y);"
            f"m=tm_fast.extract_tm(tm); np.save({str(tmp_path / (tag + '.npy'))!r}, np.concatenate([i.ravel() for i in m['include']]))")
    subprocess.run([sys.executable, "-c", code], check=True)
    return np.load(tmp_path / f"{tag}.npy")


def test_same_seed_fresh_process_identical(tmp_path):
    a = _train_in_fresh_process(5, tmp_path, "a")
    b = _train_in_fresh_process(5, tmp_path, "b")
    assert (a == b).all()


def test_different_seed_differs(tmp_path):
    a = _train_in_fresh_process(5, tmp_path, "a")
    c = _train_in_fresh_process(6, tmp_path, "c")
    assert (a != c).any()


def test_same_seed_same_process_differs():
    """tmu's C generator (fast_rand.h, a static PCG state) is never reseeded,
    so a second model trained in the SAME process with the same numpy seed
    differs from the first. Phase 6 trains every model in a fresh process."""
    X, y = rule_data(n=1500)
    a = tm_fast.extract_tm(train(X, y, clauses=30, T=10, epochs=2, seed=5))["include"]
    b = tm_fast.extract_tm(train(X, y, clauses=30, T=10, epochs=2, seed=5))["include"]
    assert any((x != z).any() for x, z in zip(a, b))


# ---------------------------------------------------------------- F audit diagnostics helpers

@pytest.fixture(scope="module")
def dcm():
    import diag_common
    return diag_common


def test_gate_orderings_hand_computed(dcm):
    """Columns: [normality, fam1, fam2]; tau_b = 0 (>= 0 -> Normal)."""
    vs = np.array([[5.0, -5, -5], [4.0, -5, -6], [-5.0, 8, 1], [-5.0, 1, 9], [-5.0, 3, 2], [1.0, -9, -9]])
    yv = np.array([0, 0, 1, 2, 1, 0])
    P = np.array([[0.5, -9, -9],      # accepted by the gate, weak normality
                  [-6.0, -9, -9]])    # gated, no family support
    # reject_then_gate: novelty = -max(normality, best family)
    vp, vn, hp, hn, acc = dcm.gate_decide("reject_then_gate", vs, P, yv, 0, [1, 2], 1 / 6, 0.0)
    assert np.allclose(vn, [-5, -4, -8, -9, -3, -1]) and np.allclose(hn, [-0.5, 6])
    assert (vp == [0, 0, 1, 2, 1, dcm.UNK]).all()           # k = 1: the least supported validation row
    assert (hp == [dcm.UNK, dcm.UNK]).all() and acc == 0.5
    # independent: novelty = -best family for every row, gate ignored for rejection
    vp, vn, hp, hn, _ = dcm.gate_decide("independent", vs, P, yv, 0, [1, 2], 1 / 6, 0.0)
    assert np.allclose(vn, [5, 5, -8, -9, -3, 9])
    assert (vp == [0, 0, 1, 2, 1, dcm.UNK]).all()           # theta = 5 (2nd largest), row 5 (9) rejected
    assert (hp == [dcm.UNK, dcm.UNK]).all()


def test_branch_ordering_rejects_inside_normal_branch(dcm):
    from importlib import util
    ev = _load("ev_t", "18_openset_eval.py")
    rng = np.random.default_rng(0)
    vs = np.c_[np.r_[rng.normal(10, 1, 100), rng.normal(-10, 1, 100)],
               np.r_[rng.normal(-10, 1, 100), rng.normal(10, 1, 100)]]
    yv = np.r_[np.zeros(100), np.ones(100)].astype(int)
    acc = vs[:, 0] >= 0
    ecd = (ev.ecdf(vs[~acc, 1:].max(1)), ev.ecdf(vs[acc, 0]))
    P = np.array([[0.2, -10.0]])                            # accepted as Normal, but far weaker than any Normal row
    vp, vn, hp, hn, a = dcm.gate_decide("branch", vs, P, yv, 0, [1], 0.05, 0.0, ecd)
    assert hp[0] == dcm.UNK and a == 1.0                    # the old two-stage could never reject this row
    assert abs((vp == dcm.UNK).mean() - 0.05) <= 0.01


def test_bank_sample_modes(dcm):
    y = np.r_[np.zeros(1000), np.ones(100), np.full(50, 2), np.full(10, 3)].astype(int)
    pool = np.arange(len(y))
    rng = np.random.default_rng(0)
    for mode in ("random", "proportional", "stratified", "balanced_attack"):
        pos, neg = dcm.bank_sample(y, 1, pool, None, mode, rng, 0)
        assert (y[pos] == 1).all() and (y[neg] != 1).all()
        assert len(neg) == len(pos) == 100 and len(np.unique(neg)) == len(neg)
    pos, neg = dcm.bank_sample(y, 1, pool, None, "stratified", rng, 0)
    c = np.bincount(y[neg], minlength=4)
    assert c[3] == 10 and c[2] == 45 and c[0] == 45         # 33 each; class 3 short by 23, redistributed
    pos, neg = dcm.bank_sample(y, 1, pool, None, "balanced_attack", rng, 0)
    c = np.bincount(y[neg], minlength=4)
    # quota: Normal 50, classes 2 and 3 25 each; class 3 has 10 rows, so its
    # shortfall of 15 is split equally over the classes with room (Normal, 2)
    assert c[3] == 10 and c[2] == 32 and c[0] == 58 and c.sum() == 100


def test_oversample_and_cap(dcm):
    y = np.r_[np.zeros(30), np.ones(5)].astype(int)
    rng = np.random.default_rng(0)
    idx = dcm.per_class_cap(y, 10, rng)
    assert np.bincount(y[idx]).tolist() == [10, 5]
    o = dcm.oversample(idx, y, rng)
    assert np.bincount(y[o]).tolist() == [10, 10] and set(o) == set(idx)


def test_early_stop_rule():
    d72 = _load("d72", "72_diagnostics.py")
    assert d72.early_stop([(1, 0.5), (2, 0.6), (5, 0.601), (10, 0.602)]) == (2, 10)
    assert d72.early_stop([(1, 0.5), (2, 0.4), (5, 0.45), (10, 0.9)]) == (1, 5)
    assert d72.early_stop([(1, 0.5), (2, 0.6), (5, 0.7), (10, 0.8)]) == (10, 10)


def test_repeated_fit_continues_training():
    """tmu keeps automaton states and weights across fit() calls, executes one
    pass per call, and predict() does not change the model (Task 3.1)."""
    X, y = rule_data()
    from tmu.tsetlin_machine import TMClassifier
    np.random.seed(3)
    tm = TMClassifier(40, 15, 3.0, weighted_clauses=True)
    tm.fit(X, y)
    s1 = [R.ta_states(tm, i).copy() for i in range(2)]
    w1 = [np.array(tm.weight_banks[i].get_weights()) for i in range(2)]
    tm.predict(X[:500])                                     # validation-style use
    assert all((R.ta_states(tm, i) == a).all() for i, a in enumerate(s1))
    assert all((np.array(tm.weight_banks[i].get_weights()) == a).all() for i, a in enumerate(w1))
    tm.fit(X, y)
    s2 = [R.ta_states(tm, i) for i in range(2)]
    # continued, not reinitialised: states move, and are not back at the initial value
    init = (1 << 7) - 1
    assert any((a != b).any() for a, b in zip(s1, s2))
    assert all((b != init).mean() > 0.5 for b in s2)
    # one pass per call: the number of example visits is the number of rows
    calls = []
    cb = tm.clause_banks[0]
    orig = type(cb).calculate_clause_outputs_update
    def counting(self, la, enc, e):
        calls.append(e)
        return orig(self, la, enc, e)
    type(cb).calculate_clause_outputs_update = counting
    try:
        tm.fit(X, y)
    finally:
        type(cb).calculate_clause_outputs_update = orig
    assert len(calls) == 2 * len(X)                         # target + one not-target class per row
    assert sorted(set(calls)) == list(range(len(X)))        # every row visited
    assert calls[:50:2] != list(range(0, 25))               # in shuffled order
