"""Numeric USD limits shared by runs, delegation, and workflows."""

import math
from sys import float_info

__all__ = ["limit_reached", "remaining_cost_usd", "validate_max_cost_usd"]

_COST_REL_TOL = 1e-9


def limit_reached(spent: float, limit: float) -> bool:
    """Return whether *spent* has reached *limit*, tolerating binary float drift on summed turn costs."""
    return spent >= limit or math.isclose(spent, limit, rel_tol=_COST_REL_TOL)


def remaining_cost_usd(spent: float, limit: float) -> float:
    """Return headroom, treating spend within the limit's float tolerance as exhausted."""
    return 0.0 if limit_reached(spent, limit) else limit - spent


def validate_max_cost_usd(value: object) -> float | None:
    """Return *value* as a positive finite USD amount, None when omitted, or raise."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= float_info.max:
        msg = "max_cost_usd must be a positive amount in USD."
        raise ValueError(msg)
    return float(value)
