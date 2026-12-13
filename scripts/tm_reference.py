"""
Independent reference implementation of Tsetlin Machine inference, written
for the implementation audit (TM_IMPLEMENTATION_AUDIT.md, Task 1).

It shares no code with tm_fast.py and is deliberately slow and literal:

  * include/exclude: each automaton's FULL state is rebuilt from tmu's bit
    planes (state = sum_b plane_b << b) and compared with the midpoint
    2^(bits-1); tm_fast instead reads only the top bit plane. A sample of
    automata is also cross-checked against tmu's own get_ta_state() and
    get_ta_action() accessors, so the bit layout is tmu's, not ours.
  * literals: x_1..x_F followed by NOT x_1..NOT x_F, the order tmu's
    encoder produces (checked separately by literal_order_check()).
  * a clause fires when every included literal is 1; a clause with no
    included literal outputs 0 at prediction time (tmu ClauseBank.c,
    cb_calculate_clause_output_predict: `output && all_exclude == 0`).
  * class vote = sum_j w_j * clause_j (signed integer weights straight from
    tmu's WeightBank), class score = clip(vote, -T, T), as
    TMClassifier.predict does.
"""
import numpy as np


def ta_states(tm, cls):
    """(C, 2F) int array of full automaton states for one class."""
    cb = tm.clause_banks[cls]
    nb = cb.number_of_state_bits_ta
    planes = cb.clause_bank.reshape(cb.number_of_clauses, cb.number_of_ta_chunks, nb)
    nlit = cb.number_of_literals
    state = np.zeros((cb.number_of_clauses, cb.number_of_ta_chunks * 32), dtype=np.int64)
    for b in range(nb):
        bits = (planes[:, :, b][:, :, None] >> np.arange(32, dtype=np.uint32)) & 1
        state |= bits.reshape(cb.number_of_clauses, -1).astype(np.int64) << b
    return state[:, :nlit]


def accessor_check(tm, cls, n=400, seed=0):
    """Compare ta_states() with tmu's own per-automaton accessors on a random
    sample. Returns the number of mismatches (state, action)."""
    cb = tm.clause_banks[cls]
    st = ta_states(tm, cls)
    rng = np.random.default_rng(seed)
    js = rng.integers(0, cb.number_of_clauses, n)
    ks = rng.integers(0, cb.number_of_literals, n)
    half = 1 << (cb.number_of_state_bits_ta - 1)
    bad_state = sum(int(st[j, k] != cb.get_ta_state(int(j), int(k))) for j, k in zip(js, ks))
    bad_action = sum(int((st[j, k] >= half) != bool(cb.get_ta_action(int(j), int(k))))
                     for j, k in zip(js, ks))
    return bad_state, bad_action


def extract(tm):
    """{"T", "include": [(C, 2F) bool], "weights": [(C,) int64]} from full states."""
    out = {"T": int(tm.T), "include": [], "weights": []}
    for i in range(tm.number_of_classes):
        half = 1 << (tm.clause_banks[i].number_of_state_bits_ta - 1)
        out["include"].append(ta_states(tm, i) >= half)
        out["weights"].append(np.array(tm.weight_banks[i].get_weights(), dtype=np.int64))
    return out


def literals(X):
    X = np.asarray(X).astype(bool)
    return np.concatenate([X, ~X], axis=1)


def clause_outputs(ref, X, cls):
    """(N, C) bool, one clause at a time."""
    L = literals(X)
    inc = ref["include"][cls]
    out = np.zeros((L.shape[0], inc.shape[0]), dtype=bool)
    for j in range(inc.shape[0]):
        idx = np.flatnonzero(inc[j])
        if idx.size:
            out[:, j] = L[:, idx].all(axis=1)
    return out


def votes(ref, X):
    """(N, K) unclipped signed vote sums (int64)."""
    return np.stack([clause_outputs(ref, X, i).astype(np.int64) @ ref["weights"][i]
                     for i in range(len(ref["include"]))], axis=1)


def scores(ref, X):
    """(N, K) clipped class scores."""
    return np.clip(votes(ref, X), -ref["T"], ref["T"])


def predict(ref, X):
    """tmu's argmax: first class with the strictly largest clipped score,
    starting from -T and class 0 (TMClassifier.predict)."""
    return scores(ref, X).argmax(axis=1)


def literal_order_check(n_features=37):
    """Encode unit vectors with tmu's encoder and confirm literal k < F is x_k
    and literal F + k is NOT x_k. Returns the number of mismatching bits."""
    import tmu.tools
    F = n_features
    nlit = 2 * F
    chunks = (nlit - 1) // 32 + 1
    X = np.vstack([np.zeros(F, np.uint32), np.eye(F, dtype=np.uint32)])
    enc = tmu.tools.encode(np.ascontiguousarray(X), X.shape[0], 1, chunks, (F, 1, 1), (F, 1), 0)
    enc = np.asarray(enc).reshape(X.shape[0], chunks)
    bits = ((enc[:, :, None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(X.shape[0], -1)[:, :nlit]
    expect = np.concatenate([X, 1 - X], axis=1)
    return int((bits != expect).sum())
