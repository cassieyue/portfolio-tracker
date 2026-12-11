"""Make engine payloads JSON-safe (strict JSON: no NaN/inf)."""
import datetime as dt
import math
from datetime import date

import numpy as np
import pandas as pd


def clean(obj):
    """Recursively make obj JSON-safe: NaN/inf -> None, numpy -> Python, dates -> ISO."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if obj is None or obj is pd.NaT or obj is pd.NA:
        return None
    if isinstance(obj, (pd.Timestamp, dt.datetime)):
        return obj.date().isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
