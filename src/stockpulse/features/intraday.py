from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from stockpulse.features.schema import IntradayConfirmation
from stockpulse.market.models import IntradaySnapshot


def build_intraday_confirmation(
    snapshot: IntradaySnapshot,
    historical_1h_volumes: Sequence[int | float] | pd.Series | None = None,
) -> IntradayConfirmation:
    """Compute +1h post-open confirmation signals from an IntradaySnapshot.

    Uses ``NaN`` for ``relative_volume_1h_20d`` when fewer than 1 valid positive
    historical 1h volume sample is available.
    """
    high = float(snapshot.high_1h)
    low = float(snapshot.low_1h)
    price = float(snapshot.price_1h)
    range_pos = (price - low) / (high - low) if high > low else 0.5

    rel_vol = float("nan")
    if historical_1h_volumes is not None:
        arr = np.asarray(list(historical_1h_volumes), dtype=np.float64)
        valid = arr[np.isfinite(arr) & (arr > 0.0)]
        if valid.size >= 1:
            baseline = float(np.mean(valid[-20:]))
            if baseline > 0.0:
                rel_vol = float(snapshot.volume_1h) / baseline

    return IntradayConfirmation(
        gap_from_prev_close_pct=float(snapshot.gap_from_prev_close_pct),
        change_from_open_pct=float(snapshot.change_from_open_pct),
        intraday_range_position=range_pos,
        relative_volume_1h_20d=rel_vol,
    )
