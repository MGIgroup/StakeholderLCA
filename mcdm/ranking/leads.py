"""Winner leads: the smallest profile change (Eq. 18, in points) after which another alternative can rank first.

A rule's score is linear in the coefficients w, so the lead is the smallest optimum of a few linear programs.
"""

import logging
from itertools import permutations

import numpy as np
from scipy.optimize import linprog

from .rules import dominators, flow_by_midpoint, votes

log = logging.getLogger(__name__)
OPTIMAL, INFEASIBLE = 0, 2


class KemenyLeads:
    """Leads under Kemeny ranking: one linear program per challenger ordering. Counts those with no solution."""

    def __init__(self, x):
        n, self.k = x.shape
        v = votes(x)
        self.orders = list(permutations(range(n)))
        # score of ordering o under w is V[o] @ w, where V[o] sums the votes of every pair o asserts
        self.V = np.array([sum(v[o[i], o[j]] for i in range(n) for j in range(i + 1, n)) for o in self.orders])
        self.first = np.array([o[0] for o in self.orders])
        # a dominated alternative can never head an optimal ordering on its own
        self.contenders = [a for a, better in enumerate(dominators(x)) if not better]
        self.solved = self.infeasible = 0

    def lead(self, w, winner):
        """Minimize sum(u) over u, v >= 0, where w' = w + u - v is a profile under which some ordering headed
        by another contender scores at least as high as every ordering headed by the winner."""
        k, eye = self.k, np.eye(self.k)
        own = self.V[self.first == winner]
        cost = np.r_[np.ones(k), np.zeros(k)]
        balance = np.r_[np.ones(k), -np.ones(k)][None, :]           # sum(u) = sum(v), so w' still sums to one
        best = np.inf
        for o in np.flatnonzero(np.isin(self.first, self.contenders) & (self.first != winner)):
            gap = own - self.V[o]
            result = linprog(cost, method="highs", bounds=[(0, None)] * (2 * k),
                             A_ub=np.vstack([np.c_[gap, -gap],      # gap @ w' <= 0
                                             np.c_[-eye, eye]]),    # w' >= 0
                             b_ub=np.r_[-(gap @ w), w], A_eq=balance, b_eq=[0])
            self.solved += 1
            if result.status == OPTIMAL:
                best = min(best, result.fun)
            elif result.status == INFEASIBLE:  # no profile lets this ordering catch up
                self.infeasible += 1
            else:
                log.warning("Kemeny lead: ordering %s skipped, not solved (%s)", self.orders[o], result.message)
        return 100 * best


def promethee_lead(x, w):
    """(winner, lead) under binary PROMETHEE II: one linear program per challenger."""
    k, eye = len(w), np.eye(len(w))
    h = flow_by_midpoint(x)
    winner = int(np.argmax(h @ w))
    best = np.inf
    for challenger in range(len(x)):
        if challenger == winner:
            continue
        # variables w', t: minimize sum(t) / 2 with t >= |w' - w| and the challenger's flow at least the winner's
        result = linprog(np.r_[np.zeros(k), np.full(k, 0.5)], method="highs", bounds=[(0, None)] * (2 * k),
                         A_ub=np.vstack([np.c_[eye, -eye], np.c_[-eye, -eye],
                                         np.r_[h[winner] - h[challenger], np.zeros(k)]]),
                         b_ub=np.r_[w, -w, 0], A_eq=np.r_[np.ones(k), np.zeros(k)][None, :], b_eq=[1])
        if result.status == INFEASIBLE:  # no profile lets this challenger catch up
            continue
        if result.status != OPTIMAL:
            raise RuntimeError(f"PROMETHEE lead not solved: {result.message}")
        best = min(best, result.fun)
    return winner, 100 * best
