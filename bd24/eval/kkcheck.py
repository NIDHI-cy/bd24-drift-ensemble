"""Does the KD-tree classifier (KK) behave like exact 5-NN?

    python -m bd24.eval.kkcheck

Refits KK on the warm-up of one full-run replay (CIC natural, seed 100), exactly
as the run did, and checks its predictions against the saved run. Then fits
scikit-learn's exact 5-NN on the same training data (KK's oversampled rows) and
compares the two on 20,000 scored rows drawn at random. Nothing is changed.
"""

import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from bd24.baselines.kdtree import K, KDTreeBaseline
from bd24.eval.realdata import DATA, load_meta, rates

FOLDER, STREAM, SEED, SAMPLE = DATA / "step4_full", "cic_natural", 100, 20_000


def main() -> None:
    meta = load_meta(FOLDER, STREAM, SEED)
    X = np.load(FOLDER / "streams" / f"{STREAM}_{SEED}_X.npy", mmap_mode="r")
    y, warm = meta["y"].astype(np.int64), meta["warmup"]
    rows = np.sort(np.random.default_rng(0).choice(np.arange(warm, len(y)), SAMPLE, replace=False))
    Xs, ys = np.asarray(X[rows]), y[rows]

    start = time.perf_counter()
    kk = KDTreeBaseline("kdtree", seed=SEED).fit(np.asarray(X[:warm]), y[:warm])
    p_kk = kk.predict(Xs)
    with open(FOLDER / "runs" / f"{STREAM}_KK_{SEED}.pkl", "rb") as f:
        saved = pickle.load(f)["predictions"][rows]
    train_X, train_y = kk.model_.X_, kk.model_.y_
    exact = KNeighborsClassifier(n_neighbors=K, algorithm="brute", n_jobs=2).fit(train_X, train_y)
    p_exact = exact.predict(Xs)
    seconds = time.perf_counter() - start

    everything = np.ones(SAMPLE, bool)
    out = dict(
        stream=STREAM, seed=SEED, sample=SAMPLE, sample_attacks=int(ys.sum()), training_rows=len(train_y),
        training_attacks=int(train_y.sum()), same_as_saved_run=float((p_kk == saved).mean()),
        agreement=float((p_kk == p_exact).mean()), agreement_attacks=float((p_kk == p_exact)[ys == 1].mean()),
        agreement_benign=float((p_kk == p_exact)[ys == 0].mean()),
        kk=rates(p_kk, ys, everything), exact_5nn=rates(p_exact, ys, everything), seconds=seconds,
    )  # fmt: skip
    Path("results/step4_kk_check.json").write_text(json.dumps(out, indent=2))
    lines = [
        "# KD-tree classifier against exact 5-NN (description only)", "",
        f"CIC natural, replay seed {SEED}. KK refitted on the warm-up as in the run; the same oversampled training data "
        f"({out['training_rows']:,} rows, {out['training_attacks']:,} attacks) for both. "
        f"{SAMPLE:,} scored rows drawn at random ({out['sample_attacks']:,} attacks).", "",
        f"- Refitted KK matches the saved run on {out['same_as_saved_run']:.2%} of the sample.",
        f"- Agreement with exact 5-NN: {out['agreement']:.2%} (attacks {out['agreement_attacks']:.2%}, benign {out['agreement_benign']:.2%}).", "",
        "| | Attack recall | FPR | G-mean |", "|---|---|---|---|",
        *[f"| {name} | {r['recall']:.3f} | {r['fpr']:.3f} | {r['gmean']:.3f} |" for name, r in (("KD-tree classifier (KK)", out["kk"]), ("Exact 5-NN", out["exact_5nn"]))],
    ]  # fmt: skip
    Path("results/step4_kk_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
