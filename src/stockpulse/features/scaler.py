from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler


class FoldScaler:
    """Fold-scoped scaler for 2D tabular and 3D sequence arrays."""

    def __init__(self, scaler_type: Literal["robust", "standard"] = "robust") -> None:
        if scaler_type not in ("robust", "standard"):
            raise ValueError(f"Unsupported scaler_type: {scaler_type!r}")
        self.scaler_type = scaler_type
        self._tab_scaler: RobustScaler | StandardScaler | None = None
        self._seq_scaler: RobustScaler | StandardScaler | None = None

    def _make_scaler(self) -> RobustScaler | StandardScaler:
        if self.scaler_type == "standard":
            return StandardScaler()
        return RobustScaler()

    def fit(
        self,
        x_tab: np.ndarray | None = None,
        x_seq: np.ndarray | None = None,
    ) -> FoldScaler:
        """Fit scalers strictly on training arrays."""
        if x_tab is not None:
            arr_tab = np.asarray(x_tab, dtype=np.float64)
            if arr_tab.ndim != 2:
                raise ValueError(f"x_tab must be 2D, got shape {arr_tab.shape}")
            self._tab_scaler = self._make_scaler().fit(arr_tab)

        if x_seq is not None:
            arr_seq = np.asarray(x_seq, dtype=np.float64)
            if arr_seq.ndim != 3:
                raise ValueError(f"x_seq must be 3D, got shape {arr_seq.shape}")
            n, seq_len, c = arr_seq.shape
            self._seq_scaler = self._make_scaler().fit(arr_seq.reshape(n * seq_len, c))

        return self

    def transform_tab(self, x_tab: np.ndarray) -> np.ndarray:
        """Transform 2D tabular array using the fitted tabular scaler."""
        if self._tab_scaler is None:
            raise RuntimeError("FoldScaler tabular scaler is not fitted yet.")
        arr = np.asarray(x_tab, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"x_tab must be 2D, got shape {arr.shape}")
        return self._tab_scaler.transform(arr)

    def transform_seq(self, x_seq: np.ndarray) -> np.ndarray:
        """Transform 3D sequence array ``(N, L, C)`` using the fitted sequence scaler."""
        if self._seq_scaler is None:
            raise RuntimeError("FoldScaler sequence scaler is not fitted yet.")
        arr = np.asarray(x_seq, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"x_seq must be 3D, got shape {arr.shape}")
        n, seq_len, c = arr.shape
        scaled = self._seq_scaler.transform(arr.reshape(n * seq_len, c))
        return scaled.reshape(n, seq_len, c).astype(np.float32)

    def save(self, path: Path | str) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: Path | str) -> FoldScaler:
        obj = pickle.loads(Path(path).read_bytes())
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FoldScaler, got {type(obj).__name__}")
        return obj
