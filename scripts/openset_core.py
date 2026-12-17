"""
Corrected open-set decision primitives (TM implementation audit, revision 2).

Every open-set decision in the Phase 6 pipeline and the audit diagnostics
goes through these functions. They replace three practices of the original
implementation:

  1. A seeded random perturbation (uniform 0 to 1e-3) added to the integer TM
     scores before class prediction and threshold calibration
     (51_nested_inner.jit, 18_openset_eval.load_run, 24_single_stage.load_mc,
     30_task2_compare.tree_rules with 1e-7 on tree probabilities). It decided
     tied class predictions at random and made a row's prediction depend on
     its position in the array.
  2. Budget counts by round(beta * n), which can exceed beta * n by one row.
  3. A class-conditional calibration that returned an over-budget threshold
     without flagging it when no threshold of the rule's family met the
     budget (audit issue A2).

Policies (all deterministic and per row; no randomness anywhere):

  class prediction   argmax of the ORIGINAL scores; ties between classes go to
                     the lowest column index (the fixed class order of the
                     score matrix). A row's prediction depends only on that
                     row's scores.
  rejection budget   a budget beta on n known validation rows allows at most
                     k_max = floor(beta * n) rejections (strict).
  threshold ties     a row is rejected only if its novelty is STRICTLY above
                     the threshold. Rows tied at the threshold are all kept,
                     so ties can only make a rule reject fewer rows than its
                     budget allows, never more. The number of validation rows
                     tied at the threshold is reported.
  normal gate        rows with normal score >= tau_B are admitted as Normal;
                     tau_B is the smallest value with at most
                     floor(0.01 * n_attack) known validation attacks admitted
                     (strict, ties kept on the attack side).
  feasibility        a calibration that cannot meet its budget returns
                     {"feasible": False, ...}; predicting with it raises
                     InfeasibleCalibration, so it cannot be used silently,
                     and selection code excludes it.
  verification       every calibrator re-applies its own decision rule to the
                     validation rows and asserts that the number of rejected
                     known rows equals the count it reports and is <= k_max.

TM_LEGACY_DECISIONS=1 restores the original implementation everywhere
(historical reproduction of Phases 3-6 only).
"""
import os

import numpy as np

LEGACY = os.environ.get("TM_LEGACY_DECISIONS") == "1"
_EPS = 1e-9


class InfeasibleCalibration(ValueError):
    """Raised when a decision is requested from an infeasible calibration."""


def max_rejections(beta, n):
    """Strict budget: at most floor(beta * n) rows (guarded against
    floating-point error such as 0.07 * 100 = 7.000000000000001)."""
    if beta <= 0 or n <= 0:
        return 0
    return int(np.floor(beta * n + _EPS))


def topk_threshold(nov, kmax):
    """Threshold theta for "reject when nov > theta" that rejects as many rows
    of `nov` as possible without exceeding kmax.

    Returns {"theta", "n_rejected", "n_tied", "kmax", "feasible": True}.
    n_tied = rows of nov equal to theta (kept because of the strict
    inequality). A global threshold can always reject zero rows, so this
    calibration is always feasible."""
    nov = np.asarray(nov, dtype=np.float64)
    if not np.isfinite(nov).all():
        raise ValueError("novelty scores must be finite")
    n = len(nov)
    if n == 0 or kmax <= 0:
        theta = float(nov.max()) if n else np.inf
    elif kmax >= n:
        theta = -np.inf
    else:
        theta = float(np.sort(nov)[::-1][kmax])          # the (kmax+1)-th largest
    n_rej = int((nov > theta).sum())
    assert n_rej <= max(kmax, 0)
    return {"theta": theta, "n_rejected": n_rej, "n_tied": int((nov == theta).sum()) if n else 0,
            "kmax": int(max(kmax, 0)), "feasible": True}


def gate_threshold(vb_attack, budget):
    """tau_B: rows with normal score >= tau_B are admitted as Normal. The
    smallest tau_B admitting at most floor(budget * n) of the given known
    validation attack rows."""
    vb_attack = np.asarray(vb_attack, dtype=np.float64)
    n = len(vb_attack)
    k = max_rejections(budget, n)
    if n == 0:
        return -np.inf
    if k >= n:
        return -np.inf
    s = np.sort(vb_attack)[::-1]
    tau = float(np.nextafter(s[k], np.inf))                # admits exactly the rows > s[k]
    assert int((vb_attack >= tau).sum()) <= k
    return tau


def argmax_fixed(S):
    """Deterministic class prediction: first column among the tied maxima."""
    return np.asarray(S).argmax(axis=1)


def class_tie_rows(S):
    """Rows whose two largest scores are equal (prediction decided by the
    tie policy, not by the scores)."""
    S = np.asarray(S)
    if S.shape[1] < 2 or len(S) == 0:
        return np.zeros(len(S), bool)
    top = np.sort(S, axis=1)
    return top[:, -1] == top[:, -2]


def check_feasible(thr):
    if thr is not None and thr.get("feasible") is False:
        raise InfeasibleCalibration(
            f"calibration infeasible: minimum achievable rejections {thr.get('min_rejected')} "
            f"> budget {thr.get('kmax')} rows")


def classcond_calibrate(rate_count, kmax, iters=60):
    """Common-quantile class-conditional calibration.

    rate_count(q) -> (n_rejected, tau) is non-decreasing in q (every per-class
    threshold is a quantile at q). Returns the largest q in [0, 1] (to
    bisection precision) with n_rejected <= kmax, or an infeasible record if
    even q = 0 rejects more than kmax."""
    c0, tau0 = rate_count(0.0)
    if c0 > kmax:
        return {"feasible": False, "kmax": int(kmax), "min_rejected": int(c0), "q": None, "tau": None}
    c1, tau1 = rate_count(1.0)
    if c1 <= kmax:
        return {"feasible": True, "kmax": int(kmax), "q": 1.0, "tau": tau1, "n_rejected": int(c1)}
    lo, hi = 0.0, 1.0                     # invariant: count(lo) <= kmax < count(hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if rate_count(mid)[0] <= kmax:
            lo = mid
        else:
            hi = mid
    c, tau = rate_count(lo)
    assert c <= kmax
    return {"feasible": True, "kmax": int(kmax), "q": lo, "tau": tau, "n_rejected": int(c)}


def standardise_params(v, own_rows, min_rows=20, sd_floor=1.0):
    """Per-column location and scale from UNPERTURBED validation scores.

    Column k uses the validation rows of its own class when there are at
    least min_rows of them, otherwise every validation row. TM votes are
    integers, so a standard deviation below one vote unit means the column is
    (almost) constant; its scale is floored at one vote (sd_floor) so that
    sub-integer differences are never amplified. Returns (mu, sd, info)."""
    v = np.asarray(v, dtype=np.float64)
    K = v.shape[1]
    mu, sd, src, floored = np.zeros(K), np.ones(K), [], []
    for k in range(K):
        rows = own_rows[k] if own_rows[k].sum() >= min_rows else np.ones(len(v), bool)
        src.append("own" if own_rows[k].sum() >= min_rows else "all")
        x = v[rows, k]
        mu[k] = float(x.mean()) if len(x) else 0.0
        s = float(x.std()) if len(x) else 0.0
        floored.append(bool(s < sd_floor))
        sd[k] = max(s, sd_floor)
    return mu, sd, {"mu": mu.tolist(), "sd": sd.tolist(), "source": src, "sd_floored": floored,
                    "sd_floor": sd_floor}
