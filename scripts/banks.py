"""
Shared training and scoring for Step 5's clause banks.

A run trains one normality branch (Normal vs every known attack) and one
detector per known attack family (that family vs everything else), each a
binary TMClassifier on a balanced sample. Training is single-threaded inside
tmu, so banks are trained in parallel worker processes; each worker returns
only the extracted clause masks and weights (tm_fast), which are then scored
in bulk in the parent.

Used by 10_train_family_banks.py for the final runs and by 17_tune_tm.py for
hyperparameter selection, so both go through exactly the same code.
"""
import multiprocessing as mp

import numpy as np

import tm_fast

N_WORKERS = 5   # 9 banks finish in two rounds instead of three
DEFAULT_CONFIG = {"clauses": 2000, "T": 200, "s": 5.0, "epochs": 1}

def balanced_binary(X, y, positive_labels, rng, max_pos=None):
    """All rows of the positive labels (optionally subsampled to max_pos) plus
    an equal number drawn from the rest, so no bank is biased by how common
    its family happens to be."""
    pos = np.where(np.isin(y, positive_labels))[0]
    if max_pos is not None and len(pos) > max_pos:
        pos = rng.choice(pos, max_pos, replace=False)
    neg_pool = np.where(~np.isin(y, positive_labels))[0]
    neg = rng.choice(neg_pool, size=min(len(pos), len(neg_pool)), replace=False)
    idx = np.concatenate([pos, neg])
    rng.shuffle(idx)
    return X[idx], np.isin(y[idx], positive_labels).astype(np.uint32)

TM_CONFIG_KEYS = {"clauses", "T", "s", "epochs", "weighted"}

def make_tm(cfg):
    """TMClassifier from a training configuration. Every key must be one that
    is used (audit revision 2: an unknown key raises instead of being silently
    ignored); "weighted" defaults to False and "epochs" to 1."""
    from tmu.tsetlin_machine import TMClassifier
    unknown = set(cfg) - TM_CONFIG_KEYS
    if unknown:
        raise ValueError(f"TM configuration keys that would be ignored: {sorted(unknown)}")
    return TMClassifier(number_of_clauses=int(cfg["clauses"]), T=int(cfg["T"]), s=float(cfg["s"]),
                        weighted_clauses=bool(cfg.get("weighted", False)))

def epochs_of(cfg):
    e = int(cfg.get("epochs", 1))
    if e < 1:
        raise ValueError(f"epochs must be >= 1, got {e}")
    return e

def fit_epochs(tm, X, y, checkpoints):
    """Run successive epochs on ONE TMClassifier (tmu keeps its Tsetlin
    automata states and clause weights between fit() calls; it initialises
    them only on the first call) and extract the model after each checkpoint.
    Returns {epoch: extracted model}."""
    out, done = {}, 0
    for ep in sorted(set(int(c) for c in checkpoints)):
        while done < ep:
            tm.fit(X, y)
            done += 1
        out[ep] = tm_fast.extract_tm(tm)
    return out

def _train_one(job):
    """Worker: train one binary bank; return its extracted model.

    If epochs_to_report is given, the model is extracted after each of those
    epoch counts, so one training run yields several epoch settings."""
    name, X, y, cfg, seed, verify_X, epochs_to_report = job
    np.random.seed(seed)                       # TMClassifier draws from the global RNG
    # revision 2: weighted_clauses from the configuration (was hard-coded False)
    tm = make_tm(cfg)
    X = np.ascontiguousarray(X, dtype=np.uint32)
    checkpoints = fit_epochs(tm, X, y, epochs_to_report or [epochs_of(cfg)])
    # every model is checked against tmu (audit: Phase 6 paths passed
    # verify_X=None, so most banks were never checked); after training and
    # extraction, so it cannot change the model
    vX = verify_X if verify_X is not None else X[:300]
    tm_fast.verify_against_tmu(tm, vX, n=len(vX))
    return name, checkpoints

def train_banks(X_fit, y_fit, families, normal_idx, cfg, seed,
                max_pos=None, verify_X=None, epochs_to_report=None, n_workers=N_WORKERS):
    """Returns {bank_name: {epochs: model}} for the normality bank ("normal")
    and one bank per family ("fam<c>")."""
    rng = np.random.default_rng(seed)
    jobs = []
    Xb, yb = balanced_binary(X_fit, y_fit, [normal_idx], rng, max_pos)
    jobs.append(("normal", Xb, yb, cfg, seed, verify_X, epochs_to_report))
    for c in families:
        Xb, yb = balanced_binary(X_fit, y_fit, [c], rng, max_pos)
        jobs.append((f"fam{c}", Xb, yb, cfg, seed, None, epochs_to_report))
    # One fresh process per bank. tmu keeps random state inside its compiled
    # code that numpy's seed does not reset, so a reused worker carries state
    # from whichever bank it trained before -- and which worker gets which
    # bank depends on timing. Fresh processes make a run reproducible.
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(n_workers, len(jobs)), maxtasksperchild=1) as pool:
        results = pool.map(_train_one, jobs, chunksize=1)
    return dict(results)

def score_banks(models, X):
    """{bank_name: margin array} -- positive minus negative class score."""
    return {name: tm_fast.binary_margin(m, X).astype(np.float32) for name, m in models.items()}

def closed_macro_f1(val_scores, y_val, families, normal_idx, missed_attack_budget=0.01):
    """Known-class macro F1 on validation for Step 5's decision with no
    unknown option: Normal when benign support clears tau_B (pinned so that at
    most `missed_attack_budget` of attack rows look benign), else the
    strongest family. Validation contains no withheld-family rows, so this is
    a legitimate selection objective."""
    from sklearn.metrics import precision_recall_fscore_support
    # margins are integers and saturate at +/-2T, so the tau_B quantile can
    # land on a value shared by most rows; a seeded jitter below the integer
    # gap breaks those ties without reordering distinct scores
    import openset_core as core
    vb = np.asarray(val_scores["normal"], dtype=np.float64)
    vf = np.stack([val_scores[f"fam{c}"] for c in families], axis=1).astype(np.float64)
    atk = y_val != normal_idx
    if core.LEGACY:
        jit = np.random.default_rng(0)
        vb = vb + jit.uniform(0, 1e-3, len(y_val))
        vf = vf + jit.uniform(0, 1e-3, vf.shape)
        tau_b = np.quantile(vb[atk], 1.0 - missed_attack_budget)
    else:                      # revision 2: strict gate budget, deterministic argmax, no jitter
        tau_b = core.gate_threshold(vb[atk], missed_attack_budget)
    pred = np.asarray(families)[vf.argmax(axis=1)]
    pred[vb >= tau_b] = normal_idx
    return float(precision_recall_fscore_support(y_val, pred, average="macro",
                                                  zero_division=0)[2])
