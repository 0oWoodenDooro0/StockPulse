from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single chronological train/validation split with purge gap."""

    fold_id: int
    train_dates: np.ndarray
    val_dates: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray


class WalkForwardSplitter:
    """Chronological walk-forward CV splitter with mandatory purge gap."""

    def __init__(
        self,
        n_splits: int = 5,
        min_train_dates: int = 120,
        val_dates: int = 20,
        purge_gap: int = 5,
        expanding: bool = True,
    ) -> None:
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        if min_train_dates < 1:
            raise ValueError("min_train_dates must be >= 1")
        if val_dates < 1:
            raise ValueError("val_dates must be >= 1")
        if purge_gap < 5:
            raise ValueError("purge_gap must be >= 5 to prevent 5d forward label overlap")
        self.n_splits = n_splits
        self.min_train_dates = min_train_dates
        self.val_dates = val_dates
        self.purge_gap = purge_gap
        self.expanding = expanding

    def split(self, dates: Sequence[date] | pd.Series | np.ndarray) -> list[WalkForwardFold]:
        """Generate chronological ``WalkForwardFold`` splits for a date array/series."""
        dates_arr = pd.to_datetime(pd.Series(dates)).dt.date.to_numpy(dtype=object)
        unique_dates = np.sort(np.unique(dates_arr))
        n_unique = len(unique_dates)

        folds: list[WalkForwardFold] = []
        for k in range(self.n_splits):
            val_start = self.min_train_dates + self.purge_gap + k * self.val_dates
            val_end = val_start + self.val_dates
            if val_end > n_unique:
                break
            train_end = val_start - self.purge_gap
            train_start = 0 if self.expanding else max(0, train_end - self.min_train_dates)

            train_d = unique_dates[train_start:train_end]
            val_d = unique_dates[val_start:val_end]
            train_idx = np.where(np.isin(dates_arr, train_d))[0]
            val_idx = np.where(np.isin(dates_arr, val_d))[0]

            folds.append(
                WalkForwardFold(
                    fold_id=k,
                    train_dates=train_d,
                    val_dates=val_d,
                    train_idx=train_idx,
                    val_idx=val_idx,
                )
            )

        if not folds:
            needed = self.min_train_dates + self.purge_gap + self.val_dates
            raise ValueError(
                f"Not enough unique dates ({n_unique}) to form a fold; need at least {needed}."
            )
        return folds
