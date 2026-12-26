# -*- coding: utf-8 -*-
"""Shared code for the Transformer+ study (search, final runs, analysis).

Everything that defines the experimental protocol lives here, so the
hyperparameter search, the final runs and the analysis cannot drift apart.

Protocol summary
----------------
* RUL target capped at H (125 for all main results).
* Inputs: 3 operating settings, sensors with > 5 distinct values on the fitting
  engines, and 9 fixed interactions op_k * s_j (s9, s11, s14).
* K-means (K = 6, float64) on the operating settings and a StandardScaler per
  cluster, both fitted on the fitting engines only.
* Validation that mimics the official test set: every validation engine is cut
  at random points (uniform between MIN_CUT cycles and its full length) and the
  model predicts RUL at the cut from the last window, left-padded when the
  observed history is shorter than the window.
* Final models: phase A trains on 80% of the training engines with early stopping
  on the other 20%; phase B re-initialises the model, refits the preprocessing on
  ALL training engines and trains for the phase-A best epoch count with the same
  learning-rate trajectory. Phase-B models are evaluated once on all official test
  engines (100 / 259 / 100 / 248).

Options for the robustness experiments (the defaults are the main protocol)
---------------------------------------------------------------------------
* fit_transform_inputs(features_mode=...): "fixed" (the nine op x {s11, s9, s14} interactions of the
  paper), "none" (no interaction terms), or "datadriven" (op x the three sensors with the largest
  absolute correlation with the capped RUL, ranked on the FITTING engines only after per-cluster
  standardisation, so that operating-condition offsets do not drive the ranking).
* build_model reads the number of regimes (embedding size) from cfg["n_regimes"], so K can vary.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
EXPECTED_TEST = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}
COLUMNS = ["unit", "cycle"] + [f"op_{j}" for j in range(1, 4)] + [f"s{j}" for j in range(1, 27)]
OPS = ["op_1", "op_2", "op_3"]
INTERACTION_SENSORS = ("s11", "s9", "s14")

# (regime embedding, SE latent-channel gate, depthwise+pointwise convolution).
FLAGS = {
    "full": (True, True, True),
    "base": (False, False, False),
    "base_regime": (True, False, False),
    "base_regime_attention": (True, True, False),
    "full_no_regime": (False, True, True),
    "full_no_attention": (True, False, True),
}
ALIASES = {"full_no_convolution": "base_regime_attention"}
DISPLAY = {
    "base": "Base Transformer",
    "base_regime": "Base + regime",
    "base_regime_attention": "Base + regime + channel attention",
    "full": "Full Transformer+",
    "full_no_regime": "Full without regime embedding",
    "full_no_attention": "Full without channel attention",
    "full_no_convolution": "Full without convolution",
}
ABLATION_ORDER = ["base", "base_regime", "base_regime_attention", "full",
                  "full_no_regime", "full_no_attention", "full_no_convolution"]

MAIN_CAP = 125
N_REGIMES = 6
REGIME_EMB_DIM = 8
MAIN_PASSES = 50          # T for every reported point prediction / uncertainty number
STORED_PASSES = 100       # MC samples stored per input (T-sensitivity uses the first T)
MIN_CUT = 20              # shortest validation history (official test minimum is 19-38)
N_CUTS = 10               # random cut points per validation engine
MAX_EPOCHS = 300
PATIENCE = 15
DEFAULT_SEEDS = [1337, 1338, 1339, 1340, 1341]
CONFIG_KEYS = ("window", "d_model", "heads", "blocks", "ff_mult", "dropout", "lr", "batch_size")


# ------------------------------------------------------------------ files
def jwrite(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def jread(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def data_dir_of(path=None):
    if path:
        return Path(path).expanduser().resolve()
    here = Path(__file__).resolve().parent / "CMAPSSData"
    return here if (here / "train_FD001.txt").exists() else Path.cwd() / "CMAPSSData"


# ------------------------------------------------------------------ data
def read_subset(folder, subset):
    folder = Path(folder)
    for part in ("train", "test", "RUL"):
        if not (folder / f"{part}_{subset}.txt").is_file():
            raise FileNotFoundError(f"Missing {folder / (part + '_' + subset + '.txt')}. "
                                    "Download C-MAPSS from NASA and put the text files in CMAPSSData/ (see README).")
    tr = pd.read_csv(folder / f"train_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    te = pd.read_csv(folder / f"test_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS)
    rul = pd.read_csv(folder / f"RUL_{subset}.txt", sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=np.float32)
    if te.unit.nunique() != EXPECTED_TEST[subset] or len(rul) != EXPECTED_TEST[subset]:
        raise ValueError(f"{subset}: expected {EXPECTED_TEST[subset]} official test engines and RUL labels")
    return tr, te, rul


def add_rul(tr, te, rul, cap):
    """Capped RUL for every training row and every test row (test: official label at last cycle)."""
    tr, te = tr.copy(), te.copy()
    tr["RUL"] = np.minimum(tr.groupby("unit").cycle.transform("max") - tr.cycle, cap).astype(np.float32)
    ids = np.sort(te.unit.unique())
    extra = dict(zip(ids, rul))
    te["RUL"] = np.minimum(te.groupby("unit").cycle.transform("max") - te.cycle + te.unit.map(extra),
                           cap).astype(np.float32)
    return tr, te


FEATURE_MODES = ("fixed", "none", "datadriven")
N_DATADRIVEN_SENSORS = 3


def select_interaction_sensors(fit_frame, sensors, k=N_DATADRIVEN_SENSORS):
    """Rank sensors by |Pearson r| with the capped RUL on the fitting rows only.

    Each sensor is first standardised within its K-means cluster (zero within-cluster spread -> 0),
    so that the ranking reflects degradation-related variation rather than operating-condition offsets.
    Ties are broken by sensor name. Returns the top-k sensor names and the full ranking.
    """
    y = fit_frame["RUL"].to_numpy(np.float64)
    scores = {}
    for s in sensors:
        z = np.zeros(len(fit_frame), np.float64)
        vals = fit_frame[s].to_numpy(np.float64)
        for r in np.unique(fit_frame["regime"].to_numpy()):
            m = fit_frame["regime"].to_numpy() == r
            sd = vals[m].std()
            if sd > 0:
                z[m] = (vals[m] - vals[m].mean()) / sd
        scores[s] = 0.0 if z.std() == 0 else float(abs(np.corrcoef(z, y)[0, 1]))
    ranking = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [s for s, _ in ranking[:k]], ranking


def fit_transform_inputs(tr, te, fit_units, n_regimes=N_REGIMES, seed=1337, norm="regime", features_mode="fixed"):
    """Fit K-means, the sensor filter and scalers on `fit_units` only; transform tr and te.

    norm="regime": one StandardScaler per K-means cluster (the method as proposed).
    norm="global": one StandardScaler for all rows (ablation: no regime-wise normalisation).
    The K-means labels are computed either way (they feed the optional regime embedding).
    features_mode: interaction terms, see FEATURE_MODES and the module docstring.
    """
    if norm not in ("regime", "global"):
        raise ValueError(f"norm must be 'regime' or 'global', not {norm!r}")
    if features_mode not in FEATURE_MODES:
        raise ValueError(f"features_mode must be one of {FEATURE_MODES}, not {features_mode!r}")
    tr, te = tr.copy(), te.copy()
    fit_rows = tr.unit.isin(fit_units)
    if not fit_rows.any():
        raise ValueError("No fitting engines")
    k = int(n_regimes)
    if k == 1:
        tr["regime"] = 0
        te["regime"] = 0
    else:
        # float64: in float32 the constant op_3 = 100 swamps the tiny op_1/op_2 variation of
        # FD001/FD003 and every row lands in one cluster (the original code used float64).
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(tr.loc[fit_rows, OPS].to_numpy(np.float64))
        tr["regime"] = km.predict(tr[OPS].to_numpy(np.float64)).astype(np.int32)
        te["regime"] = km.predict(te[OPS].to_numpy(np.float64)).astype(np.int32)
    sensors = [c for c in COLUMNS if c.startswith("s") and tr.loc[fit_rows, c].nunique() > 5]
    ranking = None
    if features_mode == "fixed":
        inter_sensors = list(INTERACTION_SENSORS)
    elif features_mode == "none":
        inter_sensors = []
    else:
        inter_sensors, ranking = select_interaction_sensors(tr.loc[fit_rows], sensors)
    interactions = []
    for s in inter_sensors:
        for o in OPS:
            f = f"{o}*{s}"
            tr[f] = tr[o] * tr[s]
            te[f] = te[o] * te[s]
            interactions.append(f)
    features = OPS + sensors + interactions
    fitted = tr.loc[fit_rows, features + ["regime"]]
    scalers = {int(r): StandardScaler().fit(g[features].to_numpy(np.float64)) for r, g in fitted.groupby("regime")}
    global_scaler = StandardScaler().fit(fitted[features].to_numpy(np.float64))
    # Cast first: pandas >= 3 refuses to write scaled floats into integer sensor columns.
    tr[features] = tr[features].astype(np.float64)
    te[features] = te[features].astype(np.float64)
    for frame in (tr, te):
        for r, group in frame.groupby("regime"):
            sc = global_scaler if norm == "global" else scalers.get(int(r), global_scaler)
            frame.loc[group.index, features] = sc.transform(group[features].to_numpy(np.float64))
    meta = {"n_clusters": k, "features": features, "n_features": len(features),
            "fit_regime_counts": {str(int(r)): int(n) for r, n in tr.loc[fit_rows, "regime"].value_counts().sort_index().items()},
            "test_regimes": sorted(int(x) for x in te.regime.unique())}
    if norm != "regime":
        meta["normalisation"] = norm
    if features_mode != "fixed":
        meta["features_mode"] = features_mode
        meta["interaction_sensors"] = inter_sensors
        if ranking is not None:
            meta["sensor_ranking_abs_r"] = [[s, round(v, 6)] for s, v in ranking]
    return tr, te, features, meta


def sliding(frame, features, window, allowed_units):
    """All full windows of the allowed engines (training rows)."""
    X, R, y, skipped = [], [], [], []
    for uid, g in frame.groupby("unit", sort=True):
        if int(uid) not in allowed_units:
            continue
        g = g.sort_values("cycle")
        n = len(g)
        if n < window:
            skipped.append(int(uid))
            continue
        vals = g[features].to_numpy(np.float32)
        reg = g.regime.to_numpy(np.int32)
        tgt = g.RUL.to_numpy(np.float32)
        idx = np.arange(window - 1, n)
        X.append(np.lib.stride_tricks.sliding_window_view(vals, window, axis=0).transpose(0, 2, 1))
        R.append(np.lib.stride_tricks.sliding_window_view(reg, window))
        y.append(tgt[idx])
    if not X:
        raise ValueError("No windows; lower the window hyperparameter")
    return (np.ascontiguousarray(np.concatenate(X)), np.ascontiguousarray(np.concatenate(R)),
            np.concatenate(y).astype(np.float32), skipped)


def padded_window(vals, reg, window):
    """Last `window` rows, left-padded with the first observed row when the history is shorter."""
    pad = max(0, window - len(vals))
    v, r = vals[-window:], reg[-window:]
    if pad:
        v = np.concatenate((np.repeat(vals[:1], pad, axis=0), v))
        r = np.concatenate((np.repeat(reg[:1], pad, axis=0), r))
    return v, r, pad


def terminal_windows(frame, features, window, subset):
    """One final-window input for EVERY official test engine."""
    X, R, Y, U, lengths, padded = [], [], [], [], [], []
    for uid, g in frame.groupby("unit", sort=True):
        g = g.sort_values("cycle")
        v, r, pad = padded_window(g[features].to_numpy(np.float32), g.regime.to_numpy(np.int32), window)
        X.append(v); R.append(r); Y.append(float(g.RUL.iloc[-1])); U.append(int(uid))
        lengths.append(len(g)); padded.append(pad)
    if len(U) != EXPECTED_TEST[subset]:
        raise AssertionError(f"Expected {EXPECTED_TEST[subset]} test engines for {subset}; got {len(U)}")
    return dict(X=np.stack(X), R=np.stack(R), y=np.array(Y, np.float32), unit=np.array(U, int),
                length=np.array(lengths, int), pad=np.array(padded, int))


def cut_windows(frame, features, window, units, n_cuts=N_CUTS, min_len=MIN_CUT, seed=2026):
    """Test-like validation inputs: each engine observed only up to random cut points.

    The label is the capped RUL at the last observed cycle, exactly like an official
    test engine. The same seed gives the same cuts for every configuration.
    """
    rng = np.random.default_rng(seed)
    X, R, Y, U, L, P = [], [], [], [], [], []
    for uid, g in frame.groupby("unit", sort=True):
        if int(uid) not in units:
            continue
        g = g.sort_values("cycle")
        vals = g[features].to_numpy(np.float32)
        reg = g.regime.to_numpy(np.int32)
        tgt = g.RUL.to_numpy(np.float32)
        n = len(g)
        for cut in rng.integers(min(min_len, n), n + 1, size=n_cuts):
            v, r, pad = padded_window(vals[:cut], reg[:cut], window)
            X.append(v); R.append(r); Y.append(float(tgt[cut - 1])); U.append(int(uid)); L.append(int(cut)); P.append(pad)
    return dict(X=np.stack(X), R=np.stack(R), y=np.array(Y, np.float32), unit=np.array(U, int),
                length=np.array(L, int), pad=np.array(P, int))


def subsample(arrays, n, seed=0):
    """Smoke tests only: keep n random rows of (X, R, y)."""
    X, R, y = arrays
    if n is None or n >= len(y):
        return X, R, y
    i = np.random.default_rng(seed).choice(len(y), n, replace=False)
    return X[i], R[i], y[i]


# ------------------------------------------------------------------ metrics
def metric(y, p):
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    d = p - y
    # Saxena et al. (2008): late predictions (d > 0) penalised with a = 10, early with a = 13.
    nasa = float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p)), "NASA_Score": nasa, "n_engines": int(len(y))}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p, np.float64) - np.asarray(y, np.float64)) ** 2)))


# ------------------------------------------------------------------ TensorFlow
def setup_tf(threads=0):
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    if threads > 0:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, threads // 2))
    return tf


def seed_tf(tf, value):
    random.seed(value); np.random.seed(value); tf.keras.utils.set_random_seed(value)


def build_model(tf, cfg, n_features, flags, n_regimes=None, regime_emb_dim=None):
    """Order inside each encoder block: SE gate -> depthwise/pointwise conv -> MHSA -> FFN.

    The embedding size follows cfg["n_regimes"] / cfg["regime_emb_dim"] (defaults 6 / 8).
    """
    n_regimes = int(n_regimes if n_regimes is not None else cfg.get("n_regimes", N_REGIMES))
    regime_emb_dim = int(regime_emb_dim if regime_emb_dim is not None else cfg.get("regime_emb_dim", REGIME_EMB_DIM))
    l = tf.keras.layers
    has_regime, has_attention, has_convolution = flags
    W, dm = int(cfg["window"]), int(cfg["d_model"])
    heads, blocks = int(cfg["heads"]), int(cfg["blocks"])
    ff, drop = int(cfg["ff_mult"]), float(cfg["dropout"])
    xin = l.Input((W, n_features), name="x")
    inputs, x = [xin], xin
    if has_regime:
        rin = l.Input((W,), dtype="int32", name="regime")
        emb = l.Embedding(int(n_regimes), int(regime_emb_dim), name="regime_emb")(rin)
        x = l.Concatenate(axis=-1)([xin, emb])
        inputs.append(rin)
    h = l.Dense(dm, activation="linear")(x)
    for i in range(blocks):
        if has_attention:
            w = l.GlobalAveragePooling1D(name=f"channel_pool_{i}")(h)
            w = l.Dense(max(1, dm // 4), activation="relu")(w)
            w = l.Dense(dm, activation="sigmoid")(w)
            h = l.Multiply()([h, l.Reshape((1, dm))(w)])
        if has_convolution:
            z = l.DepthwiseConv1D(kernel_size=5, padding="same", activation="relu")(h)
            z = l.Conv1D(dm, kernel_size=1, activation="linear")(z)
            h = l.LayerNormalization()(l.Add()([h, l.Dropout(drop)(z)]))
        z = l.MultiHeadAttention(num_heads=heads, key_dim=max(1, dm // heads), dropout=drop)(h, h)
        h = l.LayerNormalization()(l.Add()([h, l.Dropout(drop)(z)]))
        z = l.Dense(ff * dm, activation="gelu")(h)
        z = l.Dense(dm, activation="linear")(z)
        h = l.LayerNormalization()(l.Add()([h, l.Dropout(drop)(z)]))
    last = l.Lambda(lambda a: a[:, -1, :], output_shape=(dm,))(h)
    return tf.keras.Model(inputs, l.Dense(1, activation="linear", name="rul")(last), name="TransformerPlus")


def _dataset(tf, X, R, y, use_regime, batch, shuffle_seed=None):
    inp = (X, R) if use_regime else X
    ds = tf.data.Dataset.from_tensor_slices((inp, y))
    if shuffle_seed is not None:
        ds = ds.shuffle(min(len(y), 10000), seed=shuffle_seed, reshuffle_each_iteration=True)
    return ds.batch(int(batch)).prefetch(2)


def train_early_stopping(tf, cfg, flags, seed, fit, val, max_epochs=MAX_EPOCHS, patience=PATIENCE, verbose=2):
    """Phase A / search: train on `fit`, early-stop on `val` (best weights restored).

    Returns model, history dict, the learning rate used at each epoch, and the best epoch (1-based).
    """
    tf.keras.backend.clear_session()
    seed_tf(tf, seed)
    use_regime = flags[0]
    model = build_model(tf, cfg, fit[0].shape[2], flags)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=float(cfg["lr"])), loss="mse")
    lrs = []

    class LrRecorder(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            lrs.append(float(np.asarray(self.model.optimizer.learning_rate)))

    callbacks = [LrRecorder(),
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(patience),
                                                  restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                      patience=max(3, int(patience) // 2), min_lr=1e-6)]
    hist = model.fit(_dataset(tf, *fit, use_regime, cfg["batch_size"], shuffle_seed=seed),
                     validation_data=_dataset(tf, *val, use_regime, cfg["batch_size"]),
                     epochs=int(max_epochs), callbacks=callbacks, verbose=verbose)
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
    return model, hist.history, lrs, best_epoch


def train_fixed_epochs(tf, cfg, flags, seed, data, epochs, lrs, verbose=2):
    """Phase B: fresh model, all training engines, fixed epoch count, phase-A learning-rate trajectory."""
    tf.keras.backend.clear_session()
    seed_tf(tf, seed)
    use_regime = flags[0]
    model = build_model(tf, cfg, data[0].shape[2], flags)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=float(cfg["lr"])), loss="mse")
    sched = tf.keras.callbacks.LearningRateScheduler(lambda e, lr: float(lrs[min(e, len(lrs) - 1)]))
    hist = model.fit(_dataset(tf, *data, use_regime, cfg["batch_size"], shuffle_seed=seed),
                     epochs=int(epochs), callbacks=[sched], verbose=verbose)
    return model, hist.history


def predict_passes(tf, model, X, R, use_regime, passes, batch=512, training=True):
    """(passes, N) predictions. training=True keeps dropout on (MC dropout)."""
    fn = tf.function(lambda x, r: model([x, r] if use_regime else x, training=training), reduce_retracing=True)
    out = np.empty((passes, len(X)), np.float32)
    for t in range(passes):
        chunks = []
        for s in range(0, len(X), batch):
            chunks.append(np.asarray(fn(tf.constant(X[s:s + batch]), tf.constant(R[s:s + batch]))).reshape(-1))
        out[t] = np.concatenate(chunks)
    return out


# ------------------------------------------------------------------ self-test (no TensorFlow)
def self_test():
    orig = EXPECTED_TEST["FD001"]
    EXPECTED_TEST["FD001"] = 3
    try:
        rows = []
        for u, n in [(1, 2), (2, 5), (3, 7)]:
            for c in range(1, n + 1):
                rows.append(dict(unit=u, cycle=c, regime=u % 2, RUL=float(n - c), op_1=c * 1.0, op_2=u * 1.0, op_3=0.0))
        df = pd.DataFrame(rows)
        t = terminal_windows(df, OPS, 5, "FD001")
        assert list(t["pad"]) == [3, 0, 0] and list(t["y"]) == [0.0, 0.0, 0.0]
        assert np.array_equal(t["X"][0, :3], t["X"][0, 3:4].repeat(3, axis=0))
        X, R, y, skipped = sliding(df, OPS, 3, {1, 2, 3})
        assert skipped == [1] and len(y) == 3 + 5 and y[0] == 2.0           # engine 2: windows end at cycles 3..5
        c = cut_windows(df, OPS, 4, {2, 3}, n_cuts=5, min_len=2, seed=1)
        assert all(c["y"] == np.array([{2: 5, 3: 7}[u] for u in c["unit"]]) - c["length"])
        assert all((c["pad"] == np.maximum(0, 4 - c["length"])))
        assert abs(metric([1, 2], [1, 2])["RMSE"]) < 1e-12
        print("SELF-TEST PASSED")
    finally:
        EXPECTED_TEST["FD001"] = orig
