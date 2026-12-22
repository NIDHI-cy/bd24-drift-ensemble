"""Loading the real datasets in time order, with the label and change points.

Raw files stay in `DATA/raw`; nothing here fits anything to the data, so it
cannot leak future rows (see `prepare.py` for fitted steps).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bd24.eval.experiment import DATA

RAW = DATA / "raw"
CREDIT_FILE = RAW / "creditcard_openml1597" / "creditcard.arff"
CIC_FOLDER = RAW / "cicids2017_cns2022" / "csv"
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")
BENIGN = "BENIGN"
# Identity, time, the label itself, the labelling category, and the destination
# port (in this lab each attack used fixed ports, so the port alone names it).
CIC_DROPPED = (
    "id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp",
    "Label", "Attempted Category",
)  # fmt: skip


@dataclass
class Dataset:
    """Rows in replay order: features `X`, label `y` (1 = fraud or attack)."""

    X: pd.DataFrame
    y: np.ndarray
    time: pd.Series  # for ordering and reporting only, never a feature
    kind: pd.Series  # attack type or "fraud"; "" for the negative class
    day: pd.Series | None = None
    log: dict = field(default_factory=dict)  # counts of everything handled

    def change_points(self) -> dict[str, int]:
        """First row of each attack type: known changes, for evaluation only."""
        first = self.kind[self.kind != ""].drop_duplicates()
        return {name: int(row) for row, name in zip(first.index, first)}


def load_creditcard(path: Path = CREDIT_FILE) -> Dataset:
    """Ordered by `Time` (whole seconds), ties in file order."""
    lines = Path(path).read_text().splitlines()
    names = [ln.split()[1] for ln in lines if ln.lower().startswith("@attribute")]
    start = next(i for i, ln in enumerate(lines) if ln.lower().startswith("@data")) + 1
    df = pd.read_csv(path, skiprows=start, header=None, names=names, quotechar="'")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    y = df.pop("Class").astype(int).to_numpy()
    time = df.pop("Time")
    log = dict(rows=len(df), positives=int(y.sum()), **_quality(df, y))
    kind = pd.Series(np.where(y == 1, "fraud", ""), name="kind")
    return Dataset(df, y, time, kind, log=log)


CIC_CACHE = DATA / "prepared" / "cicids2017.parquet"


def load_cicids2017(folder: Path = CIC_FOLDER, workers: int = 5, cache: Path | None = CIC_CACHE) -> Dataset:
    """All five days, ordered by flow start time, ties by day and file order.

    "X - Attempted" flows count as benign, as the dataset's authors advise. The
    ordered table is cached; the cache is rebuilt if a source file changes.
    """
    sources = {p.name: p.stat().st_size for p in sorted(Path(folder).glob("*.csv"))}
    about = cache.with_suffix(".json") if cache else None
    if cache and cache.exists() and about.exists():
        saved = json.loads(about.read_text())
        if saved["sources"] == sources:
            df = pd.read_parquet(cache)
            meta = df[["_y", "_kind", "_day", "_time"]]
            X = df.drop(columns=meta.columns)
            return Dataset(X, meta["_y"].to_numpy(), meta["_time"].rename("time"),
                           meta["_kind"].rename("kind"), meta["_day"].rename("day"), saved["log"])  # fmt: skip
    data = _build_cicids2017(folder, workers)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        extra = dict(_y=data.y, _kind=data.kind.to_numpy(), _day=data.day.to_numpy(), _time=data.time.to_numpy())
        data.X.assign(**extra).to_parquet(cache, index=False)
        about.write_text(json.dumps(dict(sources=sources, log=data.log), indent=1))
    return data


def _build_cicids2017(folder: Path, workers: int) -> Dataset:
    paths = [Path(folder) / f"{d}.csv" for d in DAYS]
    if workers == 1:
        days = [_read_day(p) for p in paths]
    else:
        with ProcessPoolExecutor(min(workers, len(DAYS))) as pool:
            days = list(pool.map(_read_day, paths))
    df = pd.concat(days, ignore_index=True)
    df = df.sort_values(["Timestamp", "day_index", "id"], kind="stable").reset_index(drop=True)
    attempted = df["Label"].str.endswith(" - Attempted")
    kind = df["Label"].where(~attempted & (df["Label"] != BENIGN), "").rename("kind")
    y = (kind != "").to_numpy().astype(int)
    day = pd.Series(np.asarray(DAYS)[df["day_index"]], name="day")
    time = df["Timestamp"]
    X = df.drop(columns=[*CIC_DROPPED, "day_index"])
    log = dict(rows=len(df), positives=int(y.sum()), attempted_as_benign=int(attempted.sum()))
    log |= dict(dropped_columns=list(CIC_DROPPED), **_quality(X, y))
    return Dataset(X, y, time, kind, day, log)


def _read_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="ISO8601")
    df["day_index"] = DAYS.index(path.stem)
    text = ("id", "Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "day_index")
    features = [c for c in df.columns if c not in text]
    df[features] = df[features].astype("float32")
    return df


def _quality(X: pd.DataFrame, y: np.ndarray) -> dict:
    """Counts of infinite and missing values and duplicate rows. Nothing is removed:
    in a stream, identical flows or payments are separate events."""
    values = X.to_numpy(dtype=float)
    infinite = np.isinf(values).sum(axis=0)
    missing = np.isnan(values).sum(axis=0)
    rows = pd.util.hash_pandas_object(X, index=False).to_numpy()  # 64-bit row hashes
    pairs = pd.DataFrame(dict(row=rows, y=np.asarray(y)))
    repeat = pairs.duplicated().to_numpy()
    # rows whose exact features also occur with the other label
    conflicting = int((pairs.groupby("row")["y"].transform("nunique") > 1).sum())
    return dict(
        infinite={c: int(n) for c, n in zip(X.columns, infinite) if n},
        missing={c: int(n) for c, n in zip(X.columns, missing) if n},
        duplicate_rows=int(repeat.sum()),
        duplicate_rows_positive=int(y[repeat].sum()),
        rows_in_label_conflicts=conflicting,
    )


def first_appearance(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """True for rows whose features and label have not occurred earlier in the stream."""
    rows = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return ~pd.DataFrame(dict(row=rows, y=np.asarray(y))).duplicated().to_numpy()


THIN_SHARE = 0.01  # each attack type's share of the rows in its own time span
THIN_KEEP_WHOLE = 100  # types with fewer flows are kept whole


def thin_attacks(data: Dataset, seed: int) -> tuple[np.ndarray, dict]:
    """Rows to keep for the thinned CIC-IDS2017 run, and kept flows per type.

    All benign rows are kept. Of each attack type, a seeded random sample is kept
    so that it makes up about 1% of the benign rows plus itself between its first
    and last flow. Other attack types in the same span are not counted.
    """
    rng = np.random.default_rng(seed)
    kind = data.kind.to_numpy()
    benign = np.cumsum(data.y == 0)
    keep, kept = data.y == 0, {}
    for name in data.change_points():  # in order of first appearance
        rows = np.flatnonzero(kind == name)
        if len(rows) < THIN_KEEP_WHOLE:
            chosen = rows
        else:
            in_span = benign[rows[-1]] - (benign[rows[0] - 1] if rows[0] else 0)
            k = min(len(rows), max(1, round(THIN_SHARE / (1 - THIN_SHARE) * in_span)))
            chosen = np.sort(rng.choice(rows, size=k, replace=False))
        keep[chosen] = True
        kept[name] = dict(flows=len(rows), kept=len(chosen))
    return keep, kept


def credit_drift_row(y: np.ndarray, warmup_rows: int) -> int:
    """Row where the injected drift starts: just after the middle fraud of the
    scored part, so both sides hold the same number of frauds (one more after if odd)."""
    frauds = np.flatnonzero(y[warmup_rows:]) + warmup_rows
    return int(frauds[len(frauds) // 2 - 1] + 1)
