import numpy as np
import pandas as pd
import pytest

from bd24.core.oversampling import RecentRows, random_oversample
from bd24.data import datasets
from bd24.data.prepare import Preparer

HEADER = ["id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp",
          "Flow Duration", "Flow Bytes/s", "Label", "Attempted Category"]  # fmt: skip


def write_day(folder, day, rows):
    pd.DataFrame(rows, columns=HEADER).to_csv(folder / f"{day}.csv", index=False)


@pytest.fixture
def cic(tmp_path):
    def row(i, t, label, cat=-1, rate=1.0):
        return [i, "f", "1.1.1.1", 5, "2.2.2.2", 80, 6, t, 10 * i, rate, label, cat]

    write_day(tmp_path, "monday", [row(1, "2017-07-03 12:00:02.0", "BENIGN"),
                                   row(2, "2017-07-03 12:00:01.0", "BENIGN", rate=np.inf)])
    write_day(tmp_path, "tuesday", [row(1, "2017-07-04 12:00:00", "BENIGN"),
                                    row(2, "2017-07-04 12:00:01", "FTP-Patator - Attempted", 0),
                                    row(3, "2017-07-04 12:00:01", "FTP-Patator"),
                                    row(4, "2017-07-04 12:00:03", "SSH-Patator"),
                                    row(5, "2017-07-04 12:00:04", "FTP-Patator")])
    for day in ("wednesday", "thursday", "friday"):
        write_day(tmp_path, day, [row(1, f"2017-07-0{datasets.DAYS.index(day) + 3} 12:00:00", "BENIGN")])
    return datasets.load_cicids2017(tmp_path, workers=1, cache=tmp_path / "c.parquet")


def test_cic_is_in_time_order_with_attempted_as_benign(cic):
    assert cic.time.is_monotonic_increasing
    assert list(cic.day[:2]) == ["monday", "monday"]
    assert cic.X["Flow Duration"].iloc[0] == 20  # monday's second row started first
    assert list(cic.y) == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert cic.log["attempted_as_benign"] == 1
    assert cic.change_points() == {"FTP-Patator": 4, "SSH-Patator": 5}


def test_cic_drops_identity_time_port_and_label_columns(cic):
    assert set(cic.X.columns) == {"Protocol", "Flow Duration", "Flow Bytes/s"}
    assert cic.log["infinite"] == {"Flow Bytes/s": 1}


def test_credit_card_ordered_by_time_which_is_not_a_feature(tmp_path):
    path = tmp_path / "c.arff"
    path.write_text("@relation c\n@attribute Time numeric\n@attribute V1 numeric\n"
                    "@attribute Amount numeric\n@attribute Class {'0','1'}\n@data\n"
                    "5,0.1,10,'0'\n2,0.2,0,'1'\n2,0.3,3,'0'\n5,0.1,10,'0'\n")  # fmt: skip
    data = datasets.load_creditcard(path)
    assert list(data.time) == [2, 2, 5, 5] and "Time" not in data.X
    assert list(data.X["V1"]) == [0.2, 0.3, 0.1, 0.1] and list(data.y) == [1, 0, 0, 0]
    assert data.log["duplicate_rows"] == 1 and data.change_points() == {"fraud": 0}


def test_preparation_uses_only_warm_up_rows():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.lognormal(size=(200, 3)), columns=["a", "b", "c"])
    X["const"] = 1.0
    X.loc[5, "a"] = np.inf
    later = X.copy()
    later.iloc[100:] = later.iloc[100:] * 1000 - 7  # future rows changed
    later.loc[150, "b"] = np.nan
    first, second = Preparer("all").fit(X[:100]), Preparer("all").fit(later[:100])
    assert first.dropped_ == ["const"] == second.dropped_
    for name in ("median_", "mean_", "std_"):
        pd.testing.assert_series_equal(getattr(first, name), getattr(second, name))
    np.testing.assert_array_equal(first.transform(X[:100])[0], second.transform(later[:100])[0])
    prepared, counts = second.transform(later)
    assert np.isfinite(prepared).all() and counts == dict(infinite=1, missing=1)
    assert prepared[:100].mean(axis=0) == pytest.approx(0, abs=1e-6)


def test_amount_log_is_limited_to_named_columns():
    X = pd.DataFrame({"V1": [-1.0, 1.0, 3.0], "Amount": [0.0, np.e - 1, 10.0]})
    p = Preparer(("Amount",)).fit(X)
    assert p.mean_["V1"] == pytest.approx(1.0) and p.mean_["Amount"] == pytest.approx(np.log1p([0, np.e - 1, 10]).mean())


def test_oversampling_duplicates_benign_when_attacks_outnumber_it():
    # Unchanged Step 3 rule: every class is raised to the size of the largest one.
    X, y = np.arange(10.0).reshape(-1, 1), np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    Xo, yo = random_oversample(X, y, np.random.default_rng(0), RecentRows(2))
    assert np.bincount(yo).tolist() == [8, 8]
    assert set(Xo[len(y):, 0]) <= {0.0, 1.0}  # only benign rows were duplicated
    np.testing.assert_array_equal(Xo[: len(y)], X)  # originals kept


def test_cic_cache_gives_the_same_dataset(cic, tmp_path):
    again = datasets.load_cicids2017(tmp_path, workers=1, cache=tmp_path / "c.parquet")
    pd.testing.assert_frame_equal(again.X, cic.X)
    assert list(again.y) == list(cic.y) and list(again.kind) == list(cic.kind)
    assert list(again.day) == list(cic.day) and list(again.time) == list(cic.time)
    assert again.log == cic.log and again.change_points() == cic.change_points()


def test_duplicates_and_label_conflicts_are_counted_not_removed():
    X = pd.DataFrame({"a": [1.0, 1.0, 1.0, 2.0], "b": [0.0, 0.0, 0.0, 0.0]})
    q = datasets._quality(X, np.array([0, 0, 1, 1]))
    assert (q["duplicate_rows"], q["duplicate_rows_positive"], q["rows_in_label_conflicts"]) == (1, 0, 3)


def test_first_appearance_marks_only_the_first_copy():
    X = pd.DataFrame({"a": [1.0, 2.0, 1.0, 1.0], "b": [0.0, 0.0, 0.0, 0.0]})
    assert datasets.first_appearance(X, np.array([0, 0, 0, 1])).tolist() == [True, True, False, True]


def make_blocks(n_benign_between=990):
    kinds, y = [], []
    for name, size in (("big", 500), ("small", 40)):
        for i in range(size):  # attack rows spread evenly among benign ones
            kinds += [""] * (n_benign_between // size) + [name]
    kinds = pd.Series(kinds, name="kind")
    y = (kinds != "").to_numpy().astype(int)
    return datasets.Dataset(pd.DataFrame({"f": np.arange(len(y), dtype=float)}), y,
                            pd.Series(np.arange(len(y))), kinds)  # fmt: skip


def test_thinning_keeps_benign_and_about_one_percent_per_type():
    data = make_blocks()
    keep, kept = datasets.thin_attacks(data, seed=0)
    assert keep[data.y == 0].all()
    assert kept["small"] == dict(flows=40, kept=40)  # under 100 flows: kept whole
    rows = np.flatnonzero(data.kind.to_numpy() == "big")
    benign = int((data.y[rows[0] : rows[-1] + 1] == 0).sum())
    assert kept["big"]["kept"] == round(benign / 99) and kept["big"]["kept"] / (benign + kept["big"]["kept"]) == pytest.approx(0.01, abs=1e-3)
    again, _ = datasets.thin_attacks(data, seed=0)
    other, _ = datasets.thin_attacks(data, seed=1)
    assert (again == keep).all() and (other != keep).any()


def test_credit_drift_splits_scored_frauds_equally():
    y = np.zeros(100, dtype=int)
    y[[2, 30, 40, 50, 60, 70, 80]] = 1  # row 2 is in warm-up
    row = datasets.credit_drift_row(y, warmup_rows=10)
    assert row == 51 and y[10:row].sum() == 3 == y[row:].sum()
    y[90] = 1  # odd count: one more after
    row = datasets.credit_drift_row(y, warmup_rows=10)
    assert (y[10:row].sum(), y[row:].sum()) == (3, 4)


def test_preparation_does_not_depend_on_chunk_size():
    X = pd.DataFrame(np.random.default_rng(7).lognormal(size=(1000, 3)), columns=list("abc"))
    p = Preparer("all").fit(X[:300])
    np.testing.assert_array_equal(p.transform(X, chunk=7)[0], p.transform(X)[0])
