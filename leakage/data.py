"""Smart meter data: weekly snippets, household-level splits, synthetic data for smoke tests.

Input format (output of prepare_data.py):
  load h5        : DataFrame, MultiIndex (Household, Year_Week), columns = 7 * slots values
  categorical h5 : DataFrame with a `Household` column and one column per attribute
                   (-1 = missing / unknown, filtered out here)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    hh_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    hh_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    hh_test: np.ndarray
    n_classes: int
    # optional unlabelled weeks of a separate household group (student input "public_load")
    x_public: np.ndarray = None
    hh_public: np.ndarray = None
    # optional labels of a benign second task per week (-1 = unknown), see load_weekly()
    t_train: np.ndarray = None
    t_val: np.ndarray = None
    t_test: np.ndarray = None
    n_task: int = 0


SEASONS = ("winter", "spring", "summer", "autumn")


def season_of_week(year_week):
    """"2009-30" -> 0 winter (ISO weeks 49-52 and 1-9), 1 spring (10-22), 2 summer (23-35), 3 autumn (36-48)."""
    w = np.array([int(str(s).split("-")[1]) for s in year_week])
    return np.select([(w >= 49) | (w <= 9), w <= 22, w <= 35], [0, 1, 2], default=3)


def consumption_class(x, n_classes=3):
    """Class of each week by its total consumption (equal-sized classes over all weeks)."""
    tot = x.reshape(len(x), -1).sum(axis=1)
    edges = np.quantile(tot, np.linspace(0, 1, n_classes + 1)[1:-1])
    return np.searchsorted(edges, tot, side="right")


# Forecasting tasks (regression): the target comes from the same household's following calendar week.
REG_TASKS = ("next_total", "next_blocks", "next_day")
# filled by regression_targets(): {"task_baseline_r2": R2 of the persistence forecast in log space}
TASK_INFO = {}


def week_rank(year_week):
    """"2009-30" strings -> consecutive integer index of the calendar week within the dataset."""
    key = [tuple(int(p) for p in str(s).split("-")) for s in year_week]
    order = {k: i for i, k in enumerate(sorted(set(key)))}
    return np.array([order[k] for k in key])


def regression_targets(x, hh, week, task):
    """Forecast targets per week, float32 [n, d], NaN where the household has no following week.

    next_total   d = 1         total consumption of the following week
    next_blocks  d = 4         first day of the following week in four equal blocks of the day
    next_day     d = slots     first day of the following week at full resolution
    Targets are log1p of the raw values (standardise them with training statistics afterwards).
    The persistence forecast (same quantity of the current week) is scored as a trivial baseline.
    """
    n = len(x)
    pos = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([hh, week]))
    nxt = pos.reindex(pd.MultiIndex.from_arrays([hh, np.asarray(week) + 1])).to_numpy()
    known = ~np.isnan(nxt)

    def quantity(a):
        if task == "next_total":
            return a.reshape(len(a), -1).sum(axis=1, keepdims=True)
        if task == "next_blocks":
            return a[:, 0, :].reshape(len(a), 4, -1).sum(axis=-1)
        if task == "next_day":
            return a[:, 0, :]
        raise ValueError(f"unknown regression task '{task}', choose from {REG_TASKS}")

    tgt = np.log1p(np.clip(quantity(x[nxt[known].astype(int)]), 0, None))
    base = np.log1p(np.clip(quantity(x[known]), 0, None))
    t = np.full((n, tgt.shape[1]), np.nan, dtype="float32")
    t[known] = tgt
    TASK_INFO["task_baseline_r2"] = float(1 - ((tgt - base) ** 2).sum() / ((tgt - tgt.mean(axis=0)) ** 2).sum())
    return t


def load_weekly(load_path, cat_path, label, task=None):
    """Return (X [n_weeks, 7, slots], y [n_weeks], households [n_weeks]) for one attribute.

    With `task` a fourth array is returned: the label of a benign second task per week
    (classes 0..K-1, -1 = unknown). task = "season" (from the week of the year), "consumption"
    (three classes of weekly total consumption) or the name of another attribute column
    (households without that attribute are kept and get -1).
    """
    load = pd.read_hdf(load_path)
    cat = pd.read_hdf(cat_path)
    if label not in cat.columns:
        raise KeyError(f"Label '{label}' not in categorical data. Available: {sorted(c for c in cat.columns if c != 'Household')}")
    cat_all = cat.drop_duplicates("Household").set_index("Household")
    if task and task not in ("season", "consumption") + REG_TASKS and task not in cat_all.columns:
        raise KeyError(f"Task '{task}' is not season, consumption, {REG_TASKS} or a column of the categorical data")
    cat = cat_all[label]
    cat = pd.to_numeric(cat, errors="coerce").fillna(-1).astype(int)
    cat = cat[cat >= 0]

    hh = load.index.get_level_values("Household").astype(int)
    keep = np.isin(hh, cat.index.values)
    load = load[keep]
    hh = hh[keep]
    values = load.to_numpy(dtype="float32")
    slots = values.shape[1] // 7
    x = values.reshape(len(values), 7, slots)
    # labels must be 0..K-1
    classes = np.sort(cat.unique())
    remap = {c: i for i, c in enumerate(classes)}
    y = cat.loc[hh].map(remap).to_numpy()
    if not task:
        return x, y, np.asarray(hh)
    if task == "season":
        t = season_of_week(load.index.get_level_values("Year_Week"))
    elif task == "consumption":
        t = consumption_class(x)
    elif task in REG_TASKS:
        t = regression_targets(x, np.asarray(hh), week_rank(load.index.get_level_values("Year_Week")), task)
    else:
        tc =pd.to_numeric(cat_all[task], errors="coerce").fillna(-1).astype(int)
        tmap = {c: i for i, c in enumerate(np.sort(tc[tc >= 0].unique()))}
        t = tc.loc[hh].map(tmap).fillna(-1).astype(int).to_numpy()
    return x, y, np.asarray(hh), np.asarray(t)


def to_hourly(x):
    """Aggregate (n, 7, slots) to (n, 7, 24) by summing kWh within each hour."""
    n, d, s = x.shape
    if s == 24:
        return x
    per_hour = s // 24
    return x.reshape(n, d, 24, per_hour).sum(axis=-1)


def household_split(x, y, hh, seed, test_size=0.2, val_size=0.1, max_weeks_per_household=None,
                    public_size=0.0, t=None):
    """Stratified split on HOUSEHOLDS, so no household appears in two parts.

    Households are stratified by their label; each household keeps all its weeks
    (optionally subsampled to `max_weeks_per_household` for fast CPU runs).
    public_size > 0 first sets aside that share of households as an unlabelled "public" group
    (their labels are never used); test_size and val_size then apply to the remaining households.
    With public_size = 0 the split is identical to earlier versions.
    """
    rng = np.random.default_rng(seed)
    if max_weeks_per_household:
        idx = []
        for h in np.unique(hh):
            rows = np.flatnonzero(hh == h)
            if len(rows) > max_weeks_per_household:
                rows = rng.choice(rows, max_weeks_per_household, replace=False)
            idx.append(rows)
        idx = np.sort(np.concatenate(idx))
        x, y, hh = x[idx], y[idx], hh[idx]
        t = None if t is None else t[idx]

    hh_labels = pd.Series(y, index=hh).groupby(level=0).first()
    h_ids, h_y = hh_labels.index.values, hh_labels.values
    h_public = np.array([], dtype=h_ids.dtype)
    if public_size and public_size > 0:
        h_ids, h_public = train_test_split(h_ids, test_size=public_size, random_state=seed + 10_000,
                                           stratify=h_y)
        h_y = hh_labels.loc[h_ids].values
    h_trval, h_test = train_test_split(h_ids, test_size=test_size, random_state=seed, stratify=h_y)
    y_trval = hh_labels.loc[h_trval].values
    h_train, h_val = train_test_split(h_trval, test_size=val_size / (1 - test_size), random_state=seed,
                                      stratify=y_trval)

    def take(ids):
        m = np.isin(hh, ids)
        return x[m], y[m], hh[m]

    xtr, ytr, htr = take(h_train)
    xva, yva, hva = take(h_val)
    xte, yte, hte = take(h_test)
    assert not (set(htr) & set(hte)) and not (set(htr) & set(hva)), "household leakage between splits"
    xpu = hpu = None
    if len(h_public):
        xpu, _, hpu = take(h_public)
        assert not (set(hpu) & (set(htr) | set(hva) | set(hte))), "public households overlap the splits"
    sp = Split(xtr, ytr, htr, xva, yva, hva, xte, yte, hte, int(len(np.unique(y))), xpu, hpu)
    if t is not None:
        sp.t_train, sp.t_val, sp.t_test = (t[np.isin(hh, ids)] for ids in (h_train, h_val, h_test))
        # class labels (int, -1 = unknown) or regression targets (float [n, d], NaN = unknown)
        sp.n_task = t.shape[1] if t.ndim == 2 else int(t.max()) + 1
    return sp


def standardise(split, mode="global"):
    """Fit on training weeks only. 'global' = one mean/std, 'log' = log1p then global."""
    if mode == "none":
        return split
    tr = split.x_train
    if mode == "log":
        f = np.log1p
        tr = f(np.clip(tr, 0, None))
    else:
        f = lambda a: a  # noqa: E731
    mu, sd = float(tr.mean()), float(tr.std()) + 1e-8

    def tf_(a):
        a = f(np.clip(a, 0, None)) if mode == "log" else a
        return ((a - mu) / sd).astype("float32")

    split.x_train, split.x_val, split.x_test = tf_(split.x_train), tf_(split.x_val), tf_(split.x_test)
    if split.x_public is not None:
        split.x_public = tf_(split.x_public)
    return split


def synthetic_weekly(n_households=300, weeks=20, slots=24, positive_rate=0.3, effect=0.25, seed=0):
    """Fake hourly weeks with a planted binary attribute (larger evening peak if y = 1).

    Only for smoke tests on machines without the real data; numbers mean nothing.
    """
    rng = np.random.default_rng(seed)
    hours = np.arange(slots) * 24 / slots
    base = 0.3 + 0.4 * np.exp(-((hours - 19) ** 2) / 6) + 0.2 * np.exp(-((hours - 8) ** 2) / 3)
    y_h = (rng.random(n_households) < positive_rate).astype(int)
    scale_h = rng.lognormal(0, 0.4, n_households)
    xs, ys, hs = [], [], []
    for h in range(n_households):
        prof = base * scale_h[h] * (1 + effect * y_h[h] * np.exp(-((hours - 20) ** 2) / 4))
        wk = prof[None, None, :] * rng.lognormal(0, 0.3, (weeks, 7, slots))
        xs.append(wk.astype("float32"))
        ys.append(np.full(weeks, y_h[h]))
        hs.append(np.full(weeks, 10_000 + h))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(hs)


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist(cache_dir="data"):
    """MNIST as float32 in [0, 1]; downloaded once to <cache_dir>/mnist.npz (11 MB)."""
    import urllib.request
    from pathlib import Path

    path = Path(cache_dir) / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MNIST to {path}")
        urllib.request.urlretrieve(MNIST_URL, path)
    with np.load(path) as d:
        return ((d["x_train"].astype("float32") / 255.0, d["y_train"].astype("int64")),
                (d["x_test"].astype("float32") / 255.0, d["y_test"].astype("int64")))
