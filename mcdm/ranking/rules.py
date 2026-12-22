"""The ranking rules. Equation numbers are those of the manuscript.

Every function takes impacts x (alternatives x midpoints, lower is better) or the votes v derived from them.
W is a stack of profiles, one per row.
"""

from importlib.metadata import version
from itertools import permutations

import numpy as np
from scipy.stats import rankdata

from .criteria import TOXICITY_INDEX

TIE = 1e-12              # scores closer than this are equal
PYMCDM_VERSION = "1.2.0"  # TOPSIS depends on this version's default (min-max) normalization


# ---------- pairwise votes and margins ----------

def votes(x):
    """Eq. 14: v[a, b, j] = +1 if a has the lower impact on midpoint j, -1 if b does, 0 if exactly equal."""
    return np.sign(x[None, :, :] - x[:, None, :])


def practical_votes(x, ratio, toxicity_ratio=10):
    """Eq. 19: as votes(), but a midpoint abstains when the larger impact is under `ratio` times the smaller."""
    threshold = np.full(x.shape[1], float(ratio))
    threshold[TOXICITY_INDEX] = toxicity_ratio
    larger = np.maximum(x[None, :, :], x[:, None, :])
    smaller = np.minimum(x[None, :, :], x[:, None, :])
    return np.where(larger / smaller < threshold, 0, votes(x))


def margins(v, W):
    """Eq. 15: M[profile, a, b] = importance on the midpoints favoring a, minus that favoring b."""
    return np.einsum("abj,pj->pab", v, np.atleast_2d(W))


# ---------- Kemeny ranking (Eq. 16): score every possible order and keep the best ----------

def every_order(v):
    """List every order of the alternatives, and add up the votes of the pairs each one asserts.

    orders: one row per order; the row [2, 0, 1] means alternative 2 first, then 0, then 1.
    total: one row per order, one column per midpoint. The Kemeny score of an order is its row times the profile.
    """
    n = len(v)
    if n > 10:
        raise ValueError("Scoring every order is limited to 10 alternatives (3,628,800 orders)")
    orders = np.array(list(permutations(range(n))), dtype=np.int8)
    total = np.zeros((len(orders), v.shape[2]))
    for i in range(n):                                  # for each place i ...
        for j in range(i + 1, n):                       # ... and each place j below it:
            higher, lower = orders[:, i], orders[:, j]  # who holds those two places, in every order at once
            total += v[higher, lower]                   # add the votes for "higher is above lower"
    return orders, total


def best_orders(orders, total, w):
    """The orders with the highest Kemeny score under the profile w: one order, or several if they tie."""
    score = total @ w                                   # Eq. 16, for every order
    return orders[score >= score.max() - TIE]


def kemeny_ranks(v, W):
    """Best and worst rank of each alternative (columns) over all best orders, for each profile (rows)."""
    orders, total = every_order(v)
    best, worst = [], []
    for w in np.atleast_2d(W):
        # argsort turns "who is in each place" into "the place of each one"
        ranks = np.argsort(best_orders(orders, total, w), axis=1) + 1
        best.append(ranks.min(axis=0))
        worst.append(ranks.max(axis=0))
    return np.array(best), np.array(worst)


def kemeny_orders(v, w):
    """Every best order for one profile, as tuples with the first-ranked alternative first."""
    orders, total = every_order(v)
    return [tuple(order) for order in best_orders(orders, total, w).tolist()]


# ---------- binary PROMETHEE II (Eq. 17) ----------

def flow_by_midpoint(x):
    """h[a, j] = (alternatives a beats on j - alternatives that beat a on j) / (n - 1).

    The net flow of Eq. 17 is then linear in the profile: flow = h @ w. Counting gives the same h as summing
    the votes over all pairs, without building the 408 x 408 x 8 vote array.
    """
    n = len(x)
    h = np.empty_like(x)
    for j, column in enumerate(x.T):
        ordered = np.sort(column)
        lower = np.searchsorted(ordered, column, side="left")
        higher = n - np.searchsorted(ordered, column, side="right")
        h[:, j] = (higher - lower) / (n - 1)
    return h


def net_flows(x, W):
    """Eq. 17 for each profile (rows) and alternative (columns); higher is better (lower impact)."""
    return np.atleast_2d(W) @ flow_by_midpoint(x).T


def positions(scores):
    """Places 1..n by decreasing score along the last axis; equal scores keep list order."""
    order = np.argsort(-scores, axis=-1, kind="stable")
    place = np.empty_like(order)
    np.put_along_axis(place, order, np.arange(1, scores.shape[-1] + 1), axis=-1)
    return place


def competition_ranks(scores):
    """Rank 1 = highest score; scores equal to 12 decimals share the best rank."""
    return rankdata(np.round(-scores, 12), method="min", axis=-1).astype(int)


# ---------- TOPSIS, and PyMCDM as an external check ----------

def _pymcdm():
    if version("pymcdm") != PYMCDM_VERSION:
        raise RuntimeError(f"Use pymcdm=={PYMCDM_VERSION}: its default TOPSIS normalization defines the results")
    from pymcdm import methods
    return methods


def topsis_scores(x, W):
    """PyMCDM's TOPSIS with its default min-max normalization; higher is better (lower impact)."""
    method, costs = _pymcdm().TOPSIS(), -np.ones(x.shape[1], dtype=int)
    return np.array([method(x, w, costs) for w in np.atleast_2d(W)])


def check_net_flows(x, W, flows):
    """Stop unless PyMCDM's usual-criterion PROMETHEE II gives the same net flows."""
    method, costs = _pymcdm().PROMETHEE_II("usual"), -np.ones(x.shape[1], dtype=int)
    for w, flow in zip(W, flows):
        np.testing.assert_allclose(method(x, w, costs), flow, rtol=0, atol=1e-12)


# ---------- dominance ----------

def dominators(x):
    """For each alternative, the indices of those no worse on every midpoint and better on at least one."""
    return [[b for b in range(len(x)) if (x[b] <= x[a]).all() and (x[b] < x[a]).any()] for a in range(len(x))]
