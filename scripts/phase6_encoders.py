"""
Phase 6 revision: the feature encoders as explicit, serialisable state.

The encoders are fitted on an outer fold's fit rows only. Each transform
reproduces exactly what the training data were built with, and 55 checks
that on the stored test arrays:

  UNSW-NB15 boolean   09's medium-scale literals: quantile literals
                      (value > q, NaN -> false) of every base column and the
                      medium window columns; protocol/service/state one-hot;
                      binary pass-through columns; four relational literals
  UNSW-NB15 contin.   20's continuous_medium input: per-flow + medium window
                      columns, categorical columns as codes of the fit
                      categories, NaN/inf -> 0
  CICIDS2017 boolean  40's quantile literals of the per-flow statistics and
                      medium windows; protocol one-hot
  CICIDS2017 contin.  NaN -> 0 statistics and windows, plus the protocol code

Only numpy/pandas are imported, so the inference benchmark can load it in
a fresh process. `state_for_size` gives the arrays an encoder needs at
inference, which is what the pipeline size counts.
"""
import numpy as np
import pandas as pd

# ---------------- UNSW-NB15 ----------------

def unsw_fit(fit_df, c):
    """c: 09's constants {DROP_COLS, CATEGORICAL_COLS, WINDOW_SCALES,
    BINARY_PASSTHROUGH_COLS, WINDOW_FEATURE_SUFFIXES, QUANTILE_LEVELS}."""
    levels = np.asarray(c["QUANTILE_LEVELS"])
    base = [col for col in fit_df.columns
            if col not in c["DROP_COLS"] + c["CATEGORICAL_COLS"] + ["attack_cat"]
            and not col.startswith(tuple(f"{sc}_" for sc in c["WINDOW_SCALES"]))]
    win = [f"medium_{s}" for s in c["WINDOW_FEATURE_SUFFIXES"]]
    q = lambda col: np.nanquantile(fit_df[col].to_numpy(np.float64), levels)
    rel = [(np.nanquantile(fit_df["ct_dst_ltm"], 0.75), np.nanquantile(fit_df["ct_srv_dst"], 0.75)),
           (np.nanquantile(fit_df["synack"], 0.75), np.nanquantile(fit_df["tcprtt"], 0.75))]
    cats = [np.array(sorted(fit_df[col].dropna().unique().tolist()), dtype=object) for col in c["CATEGORICAL_COLS"]]
    cont_cols = [col for col in fit_df.columns if col not in c["DROP_COLS"] + ["attack_cat"]
                 and not col.startswith(("short_", "long_"))]
    cont_cats = [pd.Categorical(fit_df[col]).categories for col in c["CATEGORICAL_COLS"]]
    return {"base": base, "win": win, "q_base": np.stack([q(col) for col in base]),
            "q_win": np.stack([q(col) for col in win]), "cat_cols": list(c["CATEGORICAL_COLS"]),
            "cats": cats, "pass": list(c["BINARY_PASSTHROUGH_COLS"]), "rel": np.array(rel, np.float64),
            "cont_cols": cont_cols, "cont_cats": [np.asarray(x, dtype=object) for x in cont_cats]}

def _qlit(V, Q):
    Z = np.nan_to_num(V, nan=-np.inf)
    return (Z[:, :, None] > Q[None]).reshape(len(V), -1).astype(np.uint8)

def unsw_transform(st, df):
    blocks = [_qlit(df[st["base"]].to_numpy(np.float64), st["q_base"])]
    for col, cats in zip(st["cat_cols"], st["cats"]):
        v = df[col].to_numpy(dtype=object)
        blocks.append((v[:, None] == cats[None]).astype(np.uint8))
    blocks.append((df[st["pass"]].fillna(0).to_numpy(np.float64) > 0).astype(np.uint8))
    ratio = ((df["sbytes"] + 1) / (df["dbytes"] + 1)).to_numpy()
    (t1, t2), (t3, t4) = st["rel"]
    blocks.append(np.stack([ratio > 2, ratio < 0.5,
                            (df["ct_dst_ltm"] > t1).to_numpy() & (df["ct_srv_dst"] > t2).to_numpy(),
                            (df["synack"] > t3).to_numpy() & (df["tcprtt"] > t4).to_numpy()], 1).astype(np.uint8))
    blocks.append(_qlit(df[st["win"]].to_numpy(np.float64), st["q_win"]))
    return np.concatenate(blocks, 1)

def unsw_cont_transform(st, df):
    d = df[st["cont_cols"]].copy()
    for col, cats in zip(st["cat_cols"], st["cont_cats"]):
        d[col] = pd.Categorical(d[col], categories=cats).codes
    return np.nan_to_num(d.to_numpy(np.float32), nan=0, posinf=0, neginf=0)

# ---------------- CICIDS2017 ----------------

def cic_fit(Xnum_fit, proto_fit, levels, proto_all_categories):
    return {"q": np.nanquantile(Xnum_fit, levels, axis=0).T,                        # (F, 5)
            "proto": np.array(sorted(pd.Series(proto_fit).astype(str).unique().tolist()), dtype=object),
            "proto_codes": np.asarray(proto_all_categories, dtype=object)}

def cic_transform(st, Xnum, proto):
    oh = (np.asarray(pd.Series(proto).astype(str), dtype=object)[:, None] == st["proto"][None]).astype(np.uint8)
    return np.concatenate([_qlit(Xnum, st["q"]), oh], 1)

def cic_cont_transform(st, Xnum, proto):
    code = pd.Categorical(pd.Series(proto).astype(str), categories=st["proto_codes"]).codes.astype(np.float32)
    return np.concatenate([np.nan_to_num(Xnum, nan=0.0), code[:, None]], 1)

# ---------------- size ----------------

def state_for_size(st, which):
    """The arrays inference needs (column NAMES are not counted for either
    representation: inputs arrive as an ordered feature vector)."""
    if "q_base" in st:
        if which == "boolean":
            return {"q_base": st["q_base"].astype(np.float32), "q_win": st["q_win"].astype(np.float32),
                    "cats": [list(map(str, c)) for c in st["cats"]], "rel": st["rel"].astype(np.float32)}
        return {"cats": [list(map(str, c)) for c in st["cont_cats"]]}
    if which == "boolean":
        return {"q": st["q"].astype(np.float32), "proto": list(map(str, st["proto"]))}
    return {"proto_codes": list(map(str, st["proto_codes"]))}
