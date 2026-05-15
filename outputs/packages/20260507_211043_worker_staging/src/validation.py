from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_folds(y: pd.Series, n_splits: int, seed: int, shuffle: bool = True) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
    dummy = np.zeros(len(y))
    yield from splitter.split(dummy, y)
