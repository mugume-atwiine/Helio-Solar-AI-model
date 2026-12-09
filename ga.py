"""Genetic algorithm over a trained surrogate.

Decision variables: PV array size (kWp) and battery capacity (kWh).
Objective: minimise 20-year lifecycle cost from costs.py.
Constraint: predicted loss of load probability <= target, applied as a penalty
            so the population can cross infeasible ground rather than be blocked.
"""
import numpy as np
import costs


def ga(oracle, target=0.009, pop=120, gens=80, seed=0,
       bounds=((3.0, 12.0), (5.0, 60.0)), min_cap=None, record=False):
    """oracle(kwp, cap) -> predicted LLP for each candidate.

    target   reliability ceiling. Aim BELOW your true requirement: the optimiser
             pushes right up to this line, so any surrogate error lands you on
             either side of it. See the notebook, cell 18.
    min_cap  optional floor on battery size, e.g. to enforce days of autonomy.
    """
    rng = np.random.default_rng(seed)
    lo = np.array([bounds[0][0], min_cap if min_cap else bounds[1][0]])
    hi = np.array([bounds[0][1], bounds[1][1]])
    P = rng.uniform(lo, hi, (pop, 2))
    hist = []

    def fitness(P):
        L = oracle(P[:, 0], P[:, 1])
        c = costs.lcc(P[:, 0], P[:, 1])
        return c + np.maximum(L - target, 0.0)*5e10, L, c

    for g in range(gens):
        f, L, c = fitness(P)
        if record:
            hist.append(dict(gen=g, best=f.min(), mean=f.mean(),
                             kwp=P[f.argmin(), 0], cap=P[f.argmin(), 1]))
        # SELECTION - tournament of two
        i1, i2 = rng.integers(0, pop, pop), rng.integers(0, pop, pop)
        parents = P[np.where(f[i1] < f[i2], i1, i2)]
        # CROSSOVER - blend, can extrapolate slightly past either parent
        a = rng.uniform(-0.25, 1.25, (pop, 2))
        kids = a*parents + (1 - a)*parents[rng.permutation(pop)]
        # MUTATION - nudge 20% of genes
        kids += (rng.random((pop, 2)) < 0.20)*rng.normal(0, (hi - lo)*0.08, (pop, 2))
        kids = np.clip(kids, lo, hi)
        # SURVIVAL - elitist, best `pop` of parents and children together
        kf, _, _ = fitness(kids)
        both = np.vstack([P, kids]); bf = np.concatenate([f, kf])
        P = both[np.argsort(bf)[:pop]]

    f, L, c = fitness(P)
    i = int(np.argmin(f))
    out = dict(kwp=P[i, 0], cap=P[i, 1], llp=L[i], cost=c[i], feasible=L[i] <= target)
    if record:
        import pandas as pd
        out['hist'] = pd.DataFrame(hist)
    return out
