"""Small helpers shared across modules."""

from __future__ import annotations

import pandas as pd


def as_positional(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with a 0..n-1 index so labels and row positions agree.

    Everything in splitaudit works with row positions. A filtered or
    re-indexed frame has labels that differ from positions, so we reset the
    index once at the public entry points. The caller's frame is not changed,
    and nothing is copied when the index is already 0..n-1.
    """
    idx = df.index
    if isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1:
        return df
    return df.reset_index(drop=True)
