"""
Integer feasibility helper for v2 extractors.

A cell of a hyperplane arrangement is described by a sign vector
``s in {-1, +1}^N`` and a coefficient matrix ``(A, c)`` so that the
cell is

    { x in R^D : s_i * (A[i] . x + c[i]) > 0  for all i }.

This module exposes :func:`find_integer_point`, which decides whether
the cell contains an integer point and, if so, returns one.  All
hyperplane coefficients are assumed integral (as guaranteed by
:class:`dreamer.extraction.hyperplanes.Hyperplane`); together with
integer ``x`` this lets us tighten the strict inequalities ``> 0`` to
``>= 1``, which makes the problem a standard MILP feasibility instance.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import LinearConstraint, milp, Bounds

#: Longest one HiGHS call may run (user 2026-12-21).  The extractors' deadlines are checked only between calls, so
#: without it one hard instance could hang a stage.
MILP_TIME_LIMIT_SECONDS = 15


def find_integer_point(
    A: np.ndarray,
    c: np.ndarray,
    sign_vector: Sequence[int],
    *,
    bound: int = 10**6,
) -> Optional[np.ndarray]:
    """
    Return the L1-smallest integer point strictly inside the cell defined
    by ``sign_vector`` (within the box), or :data:`None` if no such point
    exists.

    For every hyperplane ``i`` the constraint is

        s_i * (A[i] . x + c[i]) >= 1

    which is equivalent to strict inequality ``> 0`` because both sides
    are integers.

    :param A: Hyperplane coefficient matrix, shape ``(N, D)``.
    :param c: Hyperplane constants, shape ``(N,)``.
    :param sign_vector: Length-``N`` sequence of ``+1`` / ``-1``.
    :param bound: Symmetric box ``|x_d| <= bound`` to keep the MILP
        bounded.  The MILP is feasible iff some point in this box
        satisfies the strict cell constraints; for genuinely unbounded
        cells a tiny ``bound`` (e.g. ``10``) is enough -- larger only
        helps when the cell's interior is shifted far from the origin.
    :raises ValueError: If shapes are inconsistent or
        ``sign_vector`` contains a non ``+/-1`` entry.
    :return: Integer point of shape ``(D,)`` or :data:`None`.  Out of time (:data:`MILP_TIME_LIMIT_SECONDS`) with a
        feasible point found, that point (valid, maybe not L1-minimal); with none, :data:`None` and a
        ``milp_time_limit`` warning event (the cell could not be witnessed, which is not the same as empty).
    """
    A = np.asarray(A, dtype=np.int64)
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(sign_vector, dtype=np.int64)
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got shape {A.shape}")
    if c.shape != (A.shape[0],):
        raise ValueError(f"c shape {c.shape} incompatible with A shape {A.shape}")
    if s.shape != (A.shape[0],):
        raise ValueError(f"sign_vector shape {s.shape} incompatible with A shape {A.shape}")
    if not np.all(np.isin(s, [-1, 1])):
        raise ValueError("sign_vector entries must be +1 or -1")

    N, D = A.shape
    # s_i * (A_i . x + c_i) >= 1  <=>  (s_i * A_i) . x >= 1 - s_i * c_i
    A_signed = (s[:, None] * A).astype(np.float64)
    # lower = (1 - s * c).astype(np.float64)
    # upper = np.full(N, np.inf)
    lower_shard = (1 - s * c).astype(np.float64)
    upper_shard = np.full(N, np.inf)

    # 2. The L1-norm auxiliary constraints
    # We introduce D new variables 't' such that t_i >= |x_i|.
    # This means: x_i - t_i <= 0   AND   x_i + t_i >= 0
    # Our full variable vector is now [x_1 ... x_D, t_1 ... t_D] (length 2D)
    
    # Create the block matrices for the linear constraints
    # Block for Shard: [A_signed, 0]
    A_shard_full = np.hstack([A_signed, np.zeros((N, D))])
    
    # Block for t >= x  => x - t <= 0
    A_t_pos = np.hstack([np.eye(D), -np.eye(D)])
    lower_t_pos = np.full(D, -np.inf)
    upper_t_pos = np.zeros(D)
    
    # Block for t >= -x => x + t >= 0
    A_t_neg = np.hstack([np.eye(D), np.eye(D)])
    lower_t_neg = np.zeros(D)
    upper_t_neg = np.full(D, np.inf)
    
    # Stack everything together
    A_full = np.vstack([A_shard_full, A_t_pos, A_t_neg])
    lower_full = np.concatenate([lower_shard, lower_t_pos, lower_t_neg])
    upper_full = np.concatenate([upper_shard, upper_t_pos, upper_t_neg])
    
    constraints = LinearConstraint(A_full, lower_full, upper_full)
    
    # 3. Bounds: x is bounded by 'bound', t is bounded by [0, bound]
    lb = np.concatenate([np.full(D, -bound), np.zeros(D)])
    ub = np.concatenate([np.full(D, bound), np.full(D, bound)])
    bounds = Bounds(lb=lb, ub=ub)
    
    # 4. Integrality: x must be integer, t can technically be continuous 
    # (it will naturally snap to integers because x is integer and we minimize t)
    integrality = np.concatenate([np.ones(D, dtype=int), np.zeros(D, dtype=int)])
    
    # 5. Objective: Minimize the sum of t (which minimizes sum of |x|)
    objective = np.concatenate([np.zeros(D), np.ones(D)])

    # constraints = LinearConstraint(A_signed, lower, upper)
    # bounds = Bounds(lb=-bound, ub=bound)
    # integrality = np.ones(D, dtype=int)
    # objective = np.zeros(D, dtype=np.float64)

    result = milp(
        c=objective,
        constraints=constraints,
        bounds=bounds,
        integrality=integrality,
        options={"time_limit": MILP_TIME_LIMIT_SECONDS},
    )
    if result.status == 1 and result.x is None:
        from dreamer.utils.logger import Logger
        Logger.event(
            "milp_time_limit",
            f"The integer-point search of cell {s.tolist()} ran out of its {MILP_TIME_LIMIT_SECONDS} s limit without a "
            f"point; this cell is skipped (it may hold a shard).",
            Logger.Levels.warning, sign_vector=s.tolist())
        return None
    if result.x is None or not (result.success or result.status == 1):
        return None
    # Decision vector is [x_1..x_D, t_1..t_D] under L1 minimisation —
    # the trailing D slacks encode |x_i| and are not part of the witness.
    pt = np.rint(result.x[:D]).astype(np.int64)
    # Final sanity check: round-tripping the MILP solution should still
    # satisfy the strict integer-tight constraint.  If rounding pushed
    # us onto a hyperplane, treat the cell as infeasible.
    if np.any(s * (A @ pt + c) < 1):
        return None
    return pt
