"""Feature preparation fitted on the warm-up rows only, then frozen."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Preparer:
    """Drops columns constant in the warm-up, replaces infinite and missing values
    by the warm-up median, applies a log, and standardises with warm-up statistics.

    `log_columns`: "all" (signed log1p of every column, for flow counts and rates)
    or a list of non-negative columns to log1p (Amount).
    """

    log_columns: str | tuple[str, ...] = ()

    def fit(self, X: pd.DataFrame) -> "Preparer":
        values = self._raw(X)
        varying = values.nunique() > 1
        self.columns_ = list(values.columns[varying])
        self.dropped_ = list(values.columns[~varying])
        values = values[self.columns_]
        self.median_ = values.median()
        logged = self._log(values.fillna(self.median_))
        self.mean_, self.std_ = logged.mean(), logged.std(ddof=0)
        self.std_[self.std_ == 0] = 1.0  # constant only after the log
        return self

    def transform(self, X: pd.DataFrame, chunk: int = 200_000) -> tuple[np.ndarray, dict]:
        """Prepared rows, and counts of the values replaced. Works in chunks of
        rows to limit memory; the result does not depend on the chunk size."""
        parts, counts = [], dict(infinite=0, missing=0)
        for start in range(0, len(X), chunk):
            part, c = self._transform(X.iloc[start : start + chunk])
            parts.append(part)
            counts = {k: counts[k] + c[k] for k in counts}
        return (np.concatenate(parts) if parts else np.empty((0, len(self.columns_)), np.float32)), counts

    def _transform(self, X: pd.DataFrame) -> tuple[np.ndarray, dict]:
        values = X[self.columns_].to_numpy(dtype=np.float64)
        bad_inf, bad_nan = np.isinf(values), np.isnan(values)
        counts = dict(infinite=int(bad_inf.sum()), missing=int(bad_nan.sum()))
        values = np.where(bad_inf | bad_nan, self.median_.to_numpy(), values)
        columns = [self.columns_.index(c) for c in self._logged()]
        part = values[:, columns]
        values[:, columns] = np.sign(part) * np.log1p(np.abs(part)) if self.log_columns == "all" else np.log1p(np.maximum(part, 0))
        return ((values - self.mean_.to_numpy()) / self.std_.to_numpy()).astype(np.float32), counts

    def _logged(self) -> list[str]:
        return self.columns_ if self.log_columns == "all" else [c for c in self.log_columns if c in self.columns_]

    def _raw(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.astype(float).replace([np.inf, -np.inf], np.nan)

    def _log(self, values: pd.DataFrame) -> pd.DataFrame:
        if self.log_columns == "all":
            return np.sign(values) * np.log1p(values.abs())
        out = values.copy()
        for c in self.log_columns:
            if c in out:
                out[c] = np.log1p(out[c].clip(lower=0))
        return out
