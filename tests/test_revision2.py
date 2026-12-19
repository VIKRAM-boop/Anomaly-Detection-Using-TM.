"""
Regression tests for audit revision 2 (TM_IMPLEMENTATION_AUDIT.md, issues
A2 and A5-A8). They test the INTENDED behaviour of the corrected default
implementation, not the defects of the original one (the original
implementation is still exercised where a test documents a defect, always
through an explicitly named *Legacy class or *_legacy function).

Run from paper 3/:   python -m pytest -q tests/

  R1  strict rejection budgets for every rule, architecture and budget
      (1%, 5%, 10%), including integer / saturated / tied / constant scores
  R2  class-conditional feasibility: detected, reported, unusable for
      prediction, excluded from selection; feasible thresholds are maximal
  R3  edge cases: small validation sets, missing classes, empty pools,
      floor vs round, the Normal gate's own budget
  R4  validation-time and test-time decisions are the same procedure
  R5  determinism of predictions (Task 3): single row, batch, order,
      inference chunk size, repetition; rejection never changes a class
  R6  score standardisation (Task 4)
  R7  training configuration is honoured (Task 6)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import banks  # noqa: E402
import openset_core as core  # noqa: E402
import tm_fast  # noqa: E402

UNK = 99
BUDGETS = (0.01, 0.05, 0.10)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def n51():
    m = _load("n51_r2", "51_nested_inner.py")
    assert not m.core.LEGACY, "tests must run with the corrected default (unset TM_LEGACY_DECISIONS)"
    return m


@pytest.fixture(scope="module")
def dcm():
    import diag_common
    return diag_common


def two_stage(ev, vb, vf, y, fams, ni):
    return ev.Calibrated({"vb": np.asarray(vb, float), "vf": np.asarray(vf, float), "y_val": np.asarray(y),
                          "families": list(fams), "meta": {"normal_idx": ni, "unknown_label": UNK}})


def random_scores(seed, n=400, K=4, kind="continuous", T=10):
    """Score matrices of different character: continuous, integer with ties,
    saturated at +-T (heavy ties), and constant columns."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    s = rng.normal(0, 3, (n, K))
    s[np.arange(n), y] += 4
    if kind == "integer":
        s = np.rint(s * 2)
    elif kind == "saturated":
        s = np.clip(np.rint(s * 4), -T, T)
    elif kind == "constant_col":
        s = np.rint(s)
        s[:, 1] = 3.0
    return s, y


KINDS = ("continuous", "integer", "saturated", "constant_col")


# ============================================================ R1 strict budgets

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(6))
def test_single_stage_budget_every_rule(n51, kind, seed):
    s, y = random_scores(seed, kind=kind)
    classes = list(range(s.shape[1]))
    for cls in (n51.ss.SingleStage, n51.RelSingle):
        sg = cls(classes, s, y, UNK)
        for rule in ("global", "margin", "classcond"):
            for b in BUDGETS:
                thr = sg.calibrate(rule, b)
                kmax = int(np.floor(b * len(s)))
                assert thr["kmax"] == kmax
                if not thr["feasible"]:
                    assert rule == "classcond" and thr["min_rejected"] > kmax
                    continue
                p, _ = sg.predict(rule, s, thr)
                n_rej = int((p == UNK).sum())
                assert n_rej == thr["n_rejected"] <= kmax, (cls, rule, b)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(6))
def test_two_stage_budget_every_rule(n51, kind, seed):
    s, y = random_scores(seed, K=4, kind=kind)
    ni, fams = 0, [1, 2, 3]
    for cls in (n51.ev.Calibrated, n51.RelCal):
        cal = cls({"vb": s[:, 0], "vf": s[:, 1:], "y_val": y, "families": fams,
                   "meta": {"normal_idx": ni, "unknown_label": UNK}})
        assert ((s[y != ni, 0] >= cal.tau_b).sum()) <= int(np.floor(0.01 * (y != ni).sum()))
        for rule in ("global", "margin", "classcond", "combined"):
            for b in BUDGETS:
                thr = cal.calibrate(rule, b)
                if not thr["feasible"]:
                    assert rule == "classcond" and thr["min_rejected"] > thr["kmax"]
                    continue
                p, _ = cal.predict(rule, s[:, 0], s[:, 1:], thr)
                assert int((p == UNK).sum()) == thr["n_rejected"] <= int(np.floor(b * len(s)))


@pytest.mark.parametrize("seed", range(4))
def test_tree_rule_budget(n51, dcm, seed):
    rng = np.random.default_rng(seed)
    P = np.round(rng.dirichlet(np.ones(3), 600), 1)           # rounded: many tied probabilities
    y = np.array([0, 1, 2])[P.argmax(1)]
    rows = n51.tree_eval(P, [P[:50]], [0, 1, 2], [("a", "b")], y, [1, 2], 0)
    for r in rows:
        assert r["known_rej"] * len(P) <= np.floor(r["budget"] * len(P)) + 1e-9


def test_floor_not_round():
    assert core.max_rejections(0.05, 30) == 1                 # round() gave 2 (1.5 -> 2)
    assert core.max_rejections(0.07, 100) == 7                # 7.000000000000001
    assert core.max_rejections(0.29, 100) == 29               # 28.999999999999996
    assert core.max_rejections(0.01, 99) == 0
    assert core.max_rejections(0.0, 1000) == 0


# ============================================================ R2 feasibility

def _infeasible_case():
    s = np.r_[np.c_[np.full(100, 0.0), np.full(100, 10.0) + np.arange(100) * 1e-3],
              np.c_[np.full(100, -5.0), np.full(100, -1.0)],
              np.c_[np.full(100, 8.0) + np.arange(100) * 1e-3, np.full(100, -9.0)]]
    y = np.r_[np.ones(100), np.zeros(200)].astype(int)
    return s, y


def test_infeasible_identified_reported_and_unusable(n51):
    s, y = _infeasible_case()
    sg = n51.ss.SingleStage([0, 1], s, y, UNK)
    thr = sg.calibrate("classcond", 0.05)
    assert thr == {**thr, "feasible": False, "kmax": 15} and thr["min_rejected"] == 100
    with pytest.raises(core.InfeasibleCalibration):
        sg.predict("classcond", s, thr)


def test_infeasible_rows_flagged_by_inner_evaluation(n51):
    s, y = _infeasible_case()
    rows = n51.eval_single([0, 1], s, [s[:10]], [("A", "B")], y, [1], 0, "single_mc", ["classcond", "global"])
    cc = [r for r in rows if r["rule"] == "classcond"]
    assert cc and all(r["feasible"] is False and np.isnan(r["J"]) for r in cc)
    assert all(r["feasible"] is True for r in rows if r["rule"] == "global")


def test_infeasible_excluded_from_selection(n51, dcm):
    s54 = _load("s54_r2", "54_nested_select.py")
    good = {"outer": "A", "inner": "B", "family": "mc", "resampling": "none", "cfg": {"clauses": 10, "T": 5},
            "arch": "single_mc", "mech": "clipped", "rule": "global", "budget": 0.05, "feasible": True}
    bad = dict(good, rule="classcond", budget=0.01, feasible=False)
    excl = s54.infeasible_candidates([{"tm": [good, bad], "trees": []}])
    assert excl == {("A", s54.cid(bad, "tm"))}
    # diagnostics selection: an infeasible decision never wins, however high its J
    rows = [{"mech": "m", "arch": "a", "rule": "classcond", "budget": 0.05, "half": "sel", "J": 0.99,
             "feasible": True},
            {"mech": "m", "arch": "a", "rule": "classcond", "budget": 0.01, "half": "sel", "J": float("nan"),
             "feasible": False},
            {"mech": "m", "arch": "a", "rule": "global", "budget": 0.05, "half": "sel", "J": 0.10,
             "feasible": True}]
    assert dcm.best_decision(rows)[1] == ("m", "a", "global")


@pytest.mark.parametrize("seed", range(5))
def test_classcond_threshold_is_maximal(n51, seed):
    """A feasible class-conditional calibration uses the budget: raising the
    common quantile by a hair would exceed it (or q is already 1)."""
    s, y = random_scores(seed, kind="continuous")
    classes = list(range(s.shape[1]))
    sg = n51.ss.SingleStage(classes, s, y, UNK)
    for b in BUDGETS:
        thr = sg.calibrate("classcond", b)
        if not thr["feasible"] or thr["q"] == 1.0:
            continue
        per = [s[y == c, c] if (y == c).sum() >= 20 else s[:, c] for c in classes]
        tau = np.array([np.quantile(v, min(1.0, thr["q"] + 1e-6)) for v in per])
        p, _ = sg.predict("classcond", s, dict(thr, tau=tau))
        assert (p == UNK).sum() > thr["kmax"] >= thr["n_rejected"]


# ============================================================ R3 edge cases

def test_ties_never_push_over_budget(n51):
    s = np.r_[np.full((40, 2), [5.0, 0.0]), np.full((60, 2), [9.0, 0.0])]   # 40 rows tied at top score 5
    y = np.zeros(100, int)
    sg = n51.ss.SingleStage([0, 1], s, y, UNK)
    thr = sg.calibrate("global", 0.10)                      # k = 10 < 40 tied rows
    p, _ = sg.predict("global", s, thr)
    assert (p == UNK).sum() == 0 and thr["n_tied"] == 40    # none of the tied block can be taken
    thr = sg.calibrate("global", 0.50)                      # k = 50 >= 40: the whole block fits
    p, _ = sg.predict("global", s, thr)
    assert (p == UNK).sum() == 40


def test_constant_scores_every_rule(n51):
    s = np.zeros((50, 3))
    y = np.repeat([0, 1], 25)
    sg = n51.ss.SingleStage([0, 1, 2], s, y, UNK)
    for rule in ("global", "margin", "classcond"):
        for b in BUDGETS:
            thr = sg.calibrate(rule, b)
            assert thr["feasible"]
            p, _ = sg.predict(rule, s, thr)
            assert (p == UNK).sum() == 0 and (p == 0).all()


@pytest.mark.parametrize("n", [1, 5, 19, 20, 30])
def test_small_validation_sets(n51, n):
    rng = np.random.default_rng(n)
    s = rng.normal(0, 1, (n, 2))
    y = rng.integers(0, 2, n)
    sg = n51.ss.SingleStage([0, 1], s, y, UNK)
    for rule in ("global", "margin", "classcond"):
        for b in BUDGETS:
            thr = sg.calibrate(rule, b)
            if thr["feasible"]:
                p, _ = sg.predict(rule, s, thr)
                assert (p == UNK).sum() <= int(np.floor(b * n))
            else:
                assert thr["min_rejected"] > thr["kmax"]


def test_missing_class_and_empty_pool(n51):
    rng = np.random.default_rng(0)
    # single stage: class 2 has no validation rows and is never predicted
    s = np.c_[rng.normal(5, 1, 200), rng.normal(0, 1, 200), np.full(200, -50.0)]
    y = np.zeros(200, int)
    sg = n51.ss.SingleStage([0, 1, 2], s, y, UNK)
    thr = sg.calibrate("classcond", 0.05)
    assert thr["feasible"] and np.isfinite(thr["tau"]).all()
    # two stage: family 2 has no validation rows -> the pooled gated attack scores
    vb = np.r_[np.full(100, 10.0), np.full(100, -10.0)]
    vf = rng.normal(0, 1, (200, 2))
    yv = np.r_[np.zeros(100), np.ones(100)].astype(int)
    cal = two_stage(n51.ev, vb, vf, yv, [1, 2], 0)
    thr = cal.calibrate("classcond", 0.05)
    assert thr["feasible"] and np.isfinite(thr["tau_k"][2])
    p, _ = cal.predict("classcond", vb, vf, thr)
    assert (p == UNK).sum() == thr["n_rejected"] <= 10
    # no known attack in validation at all: the gate admits everything, the
    # pooled scores are empty, every family threshold is -inf (never rejects)
    cal = two_stage(n51.ev, vb, vf, np.zeros(200, int), [1, 2], 0)
    thr = cal.calibrate("classcond", 0.05)
    assert thr["feasible"] and all(t == -np.inf for t in thr["tau_k"].values()) and thr["n_rejected"] == 0


def test_gate_budget_with_ties(n51):
    vb = np.r_[np.full(100, 50.0), np.full(95, -50.0), np.full(5, 7.0)]   # 5 attacks tied at the boundary
    y = np.r_[np.zeros(100), np.ones(100), np.full(5, 1)].astype(int)[:200]
    y = np.r_[np.zeros(100), np.ones(100)].astype(int)
    vf = np.zeros((200, 1))
    cal = two_stage(n51.ev, vb, vf, y, [1], 0)
    assert (vb[y == 1] >= cal.tau_b).sum() <= 1             # floor(1% of 100); the tie is kept out
    assert (vb[y == 0] >= cal.tau_b).all()


# ============================================================ R4 validation / test consistency

@pytest.mark.parametrize("kind", KINDS)
def test_validation_and_test_use_the_same_rule(n51, kind):
    """Applying the calibrated rule to the validation rows presented as a
    "test" array (shuffled) reproduces the calibration's own decisions."""
    s, y = random_scores(3, kind=kind)
    perm = np.random.default_rng(1).permutation(len(s))
    sg = n51.ss.SingleStage(list(range(s.shape[1])), s, y, UNK)
    for rule in ("global", "margin", "classcond"):
        thr = sg.calibrate(rule, 0.05)
        if not thr["feasible"]:
            continue
        pv, nv = sg.predict(rule, s, thr)
        pt, nt = sg.predict(rule, s[perm], thr)
        assert (pt == pv[perm]).all() and np.array_equal(nt, nv[perm])
        assert int((pv == UNK).sum()) == thr["n_rejected"]
    cal = two_stage(n51.ev, s[:, 0], s[:, 1:], y, [1, 2, 3], 0)
    for rule in ("global", "margin", "classcond", "combined"):
        thr = cal.calibrate(rule, 0.05)
        if not thr["feasible"]:
            continue
        pv, _ = cal.predict(rule, s[:, 0], s[:, 1:], thr)
        pt, _ = cal.predict(rule, s[perm, 0], s[perm, 1:], thr)
        assert (pt == pv[perm]).all() and int((pv == UNK).sum()) == thr["n_rejected"]


def test_rejection_never_changes_the_class(n51):
    s, y = random_scores(5, kind="saturated")
    classes = np.array([0, 1, 2, 3])
    sg = n51.ss.SingleStage(list(classes), s, y, UNK)
    closed = classes[s.argmax(1)]
    for rule in ("global", "margin", "classcond"):
        for b in BUDGETS:
            thr = sg.calibrate(rule, b)
            if thr["feasible"]:
                p, _ = sg.predict(rule, s, thr)
                keep = p != UNK
                assert (p[keep] == closed[keep]).all()
    cal = two_stage(n51.ev, s[:, 0], s[:, 1:], y, [1, 2, 3], 0)
    pc, _ = cal.predict("closed", s[:, 0], s[:, 1:], {})
    for rule in ("global", "margin", "classcond"):
        thr = cal.calibrate(rule, 0.05)
        if thr["feasible"]:
            p, _ = cal.predict(rule, s[:, 0], s[:, 1:], thr)
            assert (p[p != UNK] == pc[p != UNK]).all()


# ============================================================ R5 determinism (Task 3)

def _rule_data(n, seed, noise=0.0, F=24):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (n, F)).astype(np.uint32)
    y = ((X[:, 0] & (1 - X[:, 1])) | (X[:, 2] & X[:, 3])).astype(np.uint32)
    y = y + ((X[:, 4] & X[:, 5]) & (1 - y)) * 2
    flip = rng.random(n) < noise                       # label noise -> uncertain, tied class scores
    y[flip] = rng.integers(0, 3, int(flip.sum()))
    return X, y.astype(np.uint32)


@pytest.fixture(scope="module")
def small_tm():
    """A saturating 3-class TM (small T), so that tied class scores occur."""
    from tmu.tsetlin_machine import TMClassifier
    X, y = _rule_data(3000, 0, noise=0.4)
    np.random.seed(1)
    tm = TMClassifier(40, 4, 3.0)
    for _ in range(3):
        tm.fit(X, y)
    Xv, yv = _rule_data(800, 1)
    Xt, _ = _rule_data(300, 2)
    return tm_fast.extract_tm(tm), Xv, yv.astype(int), Xt


def _pipeline(n51, model, Xv, yv, Xbatch, mech, rule, chunk=20000, legacy=False):
    vv = tm_fast.class_votes(model, Xv, chunk=chunk)
    vb = tm_fast.class_votes(model, Xbatch, chunk=chunk)
    own = [yv == c for c in range(3)]
    f = n51.mech_scores_legacy if legacy else n51.mech_scores
    vs, (bs,) = f(vv, [vb], model["T"], yv, own)[mech]
    sg = (n51.ss.SingleStageLegacy if legacy else n51.ss.SingleStage)([0, 1, 2], vs, yv, UNK)
    thr = sg.calibrate(rule, 0.05)
    if not thr.get("feasible", True):
        return None
    return sg.predict(rule, bs, thr)[0]


@pytest.mark.parametrize("mech", ["clipped", "unclipped", "zcal"])
@pytest.mark.parametrize("rule", ["global", "margin", "classcond"])
def test_prediction_independent_of_batching_order_and_repetition(n51, small_tm, mech, rule):
    model, Xv, yv, Xt = small_tm
    full = _pipeline(n51, model, Xv, yv, Xt, mech, rule)
    if full is None:
        pytest.skip("infeasible calibration for this rule on the toy model")
    single = np.array([_pipeline(n51, model, Xv, yv, Xt[i:i + 1], mech, rule)[0] for i in range(0, 300, 15)])
    assert (single == full[0:300:15]).all()                                   # one row at a time
    perm = np.random.default_rng(3).permutation(len(Xt))
    assert (_pipeline(n51, model, Xv, yv, Xt[perm], mech, rule) == full[perm]).all()   # order
    for chunk in (1, 7, 128):
        assert (_pipeline(n51, model, Xv, yv, Xt, mech, rule, chunk=chunk) == full).all()  # batch size
    assert (_pipeline(n51, model, Xv, yv, Xt, mech, rule) == full).all()       # repetition


def test_toy_model_has_class_ties(small_tm):
    model, Xv, _, Xt = small_tm
    v = np.clip(tm_fast.class_votes(model, Xt), -model["T"], model["T"])
    assert core.class_tie_rows(v).mean() > 0.02           # the determinism tests above exercise ties


def test_legacy_jitter_depends_on_position(n51, small_tm):
    """Documents the original defect: with the per-array jitter, a tied row's
    class can change when it is evaluated in a different position."""
    model, Xv, yv, Xt = small_tm
    full = _pipeline(n51, model, Xv, yv, Xt, "clipped", "global", legacy=True)
    perm = np.random.default_rng(3).permutation(len(Xt))
    permuted = _pipeline(n51, model, Xv, yv, Xt[perm], "clipped", "global", legacy=True)
    assert (permuted != full[perm]).any()


def test_class_tie_policy_is_lowest_column():
    S = np.array([[3, 3, 1], [1, 5, 5], [2, 2, 2], [0, 1, 0]])
    assert core.argmax_fixed(S).tolist() == [0, 1, 0, 1]
    assert core.class_tie_rows(S).tolist() == [True, True, True, False]


# ============================================================ R6 standardisation (Task 4)

def test_zcal_parameters_from_unperturbed_validation_scores(n51):
    rng = np.random.default_rng(0)
    vv = rng.integers(-20, 20, (300, 3)).astype(np.int64)
    vv[:, 2] = 4                                             # constant column
    vv[:150, 1] = 7
    vv[150:, 1] = np.r_[np.full(149, 7), 8]                  # near-constant (sd < 1 vote)
    y = np.repeat([0, 1, 2], 100)
    own = [y == c for c in range(3)]
    pu = rng.integers(-20, 20, (50, 3)).astype(np.int64)
    out, info = n51.mech_scores(vv, [pu], 30, y, own, return_params=True)
    v = vv.astype(float)
    assert info["mu"][0] == pytest.approx(v[y == 0, 0].mean()) and info["sd"][0] == pytest.approx(v[y == 0, 0].std())
    assert info["sd"][2] == 1.0 and info["sd_floored"][2]           # zero variance -> one vote
    assert info["sd"][1] == 1.0 and info["sd_floored"][1]           # near-zero variance -> one vote
    zv, (zp,) = out["zcal"]
    assert np.allclose(zv[:, 2], 0.0)                               # constant column stays constant
    assert np.isfinite(zv).all() and np.isfinite(zp).all()
    assert np.abs(zv).max() < 100 and np.abs(zp).max() < 100        # no amplification
    # the same fitted parameters for every array: a row has the same z wherever it appears
    out2 = n51.mech_scores(vv, [vv[:7]], 30, y, own)
    assert np.array_equal(out2["zcal"][1][0], out2["zcal"][0][:7])


def test_legacy_zcal_amplified_the_jitter(n51):
    """Documents the original defect: a constant column standardised after
    the jitter becomes noise of unit variance."""
    vv = np.c_[np.arange(300) % 40, np.full(300, 4)].astype(np.int64)
    y = np.repeat([0, 1], 150)
    leg = n51.mech_scores_legacy(vv, [vv], 30, y, [y == 0, y == 1])["zcal"][0]
    assert leg[:, 1].std() > 0.5                                    # pure jitter, rescaled
    assert n51.mech_scores(vv, [vv], 30, y, [y == 0, y == 1])["zcal"][0][:, 1].std() == 0.0


# ============================================================ R7 training configuration (Task 6)

def _count_calls(monkeypatch):
    from tmu.tsetlin_machine import TMClassifier
    calls = {"fit": 0, "initialize": 0, "weighted": []}
    of, oi, oinit = TMClassifier.fit, TMClassifier.initialize, TMClassifier.__init__

    def fit(self, *a, **k):
        calls["fit"] += 1
        return of(self, *a, **k)

    def initialize(self, *a, **k):
        calls["initialize"] += 1
        return oi(self, *a, **k)

    def init(self, *a, **k):
        calls["weighted"].append(k.get("weighted_clauses"))
        return oinit(self, *a, **k)
    monkeypatch.setattr(TMClassifier, "fit", fit)
    monkeypatch.setattr(TMClassifier, "initialize", initialize)
    monkeypatch.setattr(TMClassifier, "__init__", init)
    return calls


def test_mc_training_runs_the_configured_epochs(n51, monkeypatch):
    calls = _count_calls(monkeypatch)
    X, y = _rule_data(1500, 0)
    models, tm = n51.fit_mc({"clauses": 30, "T": 10, "s": 3.0, "epochs": 3, "weighted": True}, X, y, 5)
    assert calls["fit"] == 3 and calls["initialize"] == 1          # 3 epochs, states never re-initialised
    assert calls["weighted"] == [True] and list(models) == [3]
    w = np.concatenate([np.asarray(x) for x in models[3]["weights"]])
    assert np.abs(w).max() > 1                                       # weights learned, not reset to 1


def test_mc_checkpoints_continue_one_machine(n51, monkeypatch):
    calls = _count_calls(monkeypatch)
    X, y = _rule_data(1500, 0)
    models, _ = n51.fit_mc({"clauses": 30, "T": 10, "s": 3.0, "epochs": 1}, X, y, 5, checkpoints=[1, 2, 4])
    assert calls["fit"] == 4 and calls["initialize"] == 1 and sorted(models) == [1, 2, 4]
    inc = [np.concatenate([i.ravel() for i in models[e]["include"]]) for e in (1, 2, 4)]
    assert (inc[0] != inc[1]).any() and (inc[1] != inc[2]).any()     # training continued


def test_bank_training_honours_epochs_and_weighting(monkeypatch):
    calls = _count_calls(monkeypatch)
    X, y = _rule_data(1500, 0)
    yb = (y == 1).astype(np.uint32)
    name, ck = banks._train_one(("b", X, yb, {"clauses": 20, "T": 8, "s": 3.0, "epochs": 2, "weighted": True},
                                 3, None, None))
    assert calls["fit"] == 2 and calls["initialize"] == 1 and calls["weighted"] == [True] and list(ck) == [2]


def test_unknown_configuration_keys_are_rejected(n51):
    X, y = _rule_data(200, 0)
    with pytest.raises(ValueError, match="ignored"):
        n51.fit_mc({"clauses": 10, "T": 5, "s": 3.0, "epochs": 1, "boost": True}, X, y, 1)
    with pytest.raises(ValueError):
        banks.make_tm({"clauses": 10, "T": 5, "s": 3.0, "max_included_literals": 8})


def test_outer_refit_model_key_keeps_training_parameters(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["55_outer_refit.py", "unsw"])
    o55 = _load("o55_r2", "55_outer_refit.py")
    base = {"arch": "single_mc", "family": "mc", "resampling": "none"}
    p6 = dict(base, cfg={"clauses": 300, "T": 15, "s": 5.0, "epochs": 1})
    assert o55.mkey(p6) == ("mc", "none", 300, 15)                    # Phase 6 keys unchanged
    longer = dict(base, cfg={"clauses": 300, "T": 15, "s": 5.0, "epochs": 5, "weighted": True})
    assert o55.mkey(longer) == ("mc", "none", 300, 15, 5.0, 5, True)
    with pytest.raises(ValueError):
        o55.mkey(dict(base, cfg={"clauses": 300, "T": 15, "s": 5.0, "boost": 1}))


# ---------------- revision 3, Task 1: infeasible calibrations in seed aggregates ----------------

def _row(dec, half, b, feasible, J, rec=0.5):
    return {"mech": dec[0], "arch": dec[1], "rule": dec[2], "half": half, "budget": b, "dir": "x",
            "feasible": feasible, "J": J if feasible else float("nan"),
            "pu_recall": rec if feasible else float("nan"), "katk_f1": 0.9 if feasible else float("nan")}


def _rows(feasible_primary):
    """Two decisions: P (selected) and Q (alternative). P is infeasible at the
    budgets in feasible_primary=False positions."""
    import diag_r2 as r2
    P, Q = ("unclipped", "single_mc", "classcond"), ("range", "single_mc", "global")
    rows = []
    for b, fp in zip(r2.BUDGETS, feasible_primary):
        for h in ("sel", "rep"):
            rows.append(_row(P, h, b, fp, 0.9, rec=0.9))
            rows.append(_row(Q, h, b, True, 0.6 if h == "sel" else 0.1, rec=0.6))
    return rows, P, Q


def test_seed_report_falls_back_on_selection_half_only():
    import diag_r2 as r2
    rows, P, Q = _rows([False, True, True])
    rep = r2.seed_report(rows, P)
    assert rep["0.01"]["status"] == "fallback" and rep["0.01"]["fallback_decision"] == list(Q)
    assert rep["0.01"]["fallback_J_sel"] == 0.6           # the selection-half J, not the rep-half one
    assert rep["0.05"]["status"] == rep["0.10"]["status"] == "primary"


def test_seed_report_marks_failure_when_nothing_is_feasible():
    import diag_r2 as r2
    rows, P, Q = _rows([False, True, True])
    rows = [r for r in rows if not (r["mech"] == Q[0] and abs(r["budget"] - 0.01) < 1e-9)]
    assert r2.seed_report(rows, P)["0.01"]["status"] == "failed"


def test_aggregate_never_drops_a_seed_silently(monkeypatch):
    import diag_r2 as r2
    monkeypatch.setattr(sys, "argv", ["82_r2_diagnostics.py"])
    d82 = _load("d82_r3", "82_r2_diagnostics.py")
    ok, P, _ = _rows([True, True, True])
    bad, _, _ = _rows([False, True, True])
    per_seed = {s: {"report": r2.seed_report(rw, P), "train_s": 1.0, "size_compact": 1.0}
                for s, rw in ((42, ok), (7, ok), (99, bad))}
    a = d82.aggregate(per_seed)["0.01"]
    assert (a["n_seeds"], a["n_primary"], a["n_fallback"], a["n_failed"]) == (3, 2, 1, 0) and a["complete"]
    assert a["status_by_seed"]["99"] == "fallback" and a["primary_only"]["n"] == 2
    assert abs(a["pu_recall"][0] - (0.9 + 0.9 + 0.6) / 3) < 1e-12        # all three seeds enter the mean
    per_seed[99]["report"]["0.01"] = {"feasible": False, "status": "failed"}
    a = d82.aggregate(per_seed)["0.01"]
    assert a["n_failed"] == 1 and not a["complete"]
