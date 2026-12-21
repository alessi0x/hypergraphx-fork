"""Tests for get_svc, comparing the current implementation with the original.

At each order, get_svc skips the sub-groups of the groups already validated at higher
orders. The original kept those sub-groups in a list, so every candidate group was
checked against all of them (quadratic once many groups validate); the current one
keeps them in a set. ``_get_svc_old`` below is that original, copied verbatim, so
both versions can be compared here: the tests check they return the same table and
that the new one is faster, and running this file as a script prints a timing table:

    PYTHONPATH=. python tests/filters/test_get_svc_old_vs_new.py
"""

import random
import time
from collections import Counter, defaultdict
from itertools import combinations
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
import pytest
from scipy.special import binom

from hypergraphx import Hypergraph
from hypergraphx.filters.statistical_filters import (
    _approximated_pvalue,
    _get_bipartite_representation,
    get_svc,
)


def _get_svc_old(
    hypergraph,
    min_order=2,
    max_order=None,
    alpha=0.01,
    mp: bool = False,
    n_jobs: int | None = None,
    max_groups: int | None = None,
):
    """The original get_svc, verbatim (docstring removed): ``drop`` is a list."""
    df = _get_bipartite_representation(hypergraph)

    observables = df.groupby("b")["a"].apply(lambda x: tuple(sorted(x))).tolist()

    if max_order:
        max_order = min(max_order, max(map(len, observables)))
    else:
        max_order = max(map(len, observables))

    s_groups = []
    neigh_set_a_sub = dict(df.groupby("a")["b"].apply(list).reset_index().values)
    N = df.b.nunique()
    na = df.a.nunique()

    svh_dfs = []

    for order in list(range(min_order, max_order + 1))[::-1]:
        drop = []
        for l in list(map(lambda x: tuple(combinations(x, order)), s_groups)):
            drop.extend(l)

        deg_a = Counter(df.a)
        groups = defaultdict(int)
        for l in map(
            lambda x: tuple(combinations(x, order)),
            filter(lambda x: len(x) >= order, observables),
        ):
            for g in l:
                if g not in drop:
                    groups[g] += 1

        tuples_params = [
            tuple([groups[i], N]) + tuple([deg_a[ii] for ii in i]) for i in groups
        ]
        if max_groups is not None and len(tuples_params) > max_groups:
            raise ValueError(
                f"Too many groups to test (order={order}): {len(tuples_params)} > {max_groups}. "
                "Increase max_groups, reduce max_order, or pre-filter your hypergraph."
            )
        if mp:
            p = Pool(processes=cpu_count() if n_jobs is None else n_jobs)
            pvalues = dict(zip(groups, p.map(_approximated_pvalue, tuples_params)))
            p.close()
        else:
            pvalues = dict(zip(groups, map(_approximated_pvalue, tuples_params)))

        n_possible = binom(na, order)
        bonf = alpha / n_possible

        temp_df = pd.DataFrame(pvalues.items())
        try:
            temp_df.columns = ["group", "pvalue"]
        except ValueError:
            temp_df = pd.DataFrame(columns=["group", "pvalue"])
        ps = np.sort(temp_df.pvalue)
        k = np.arange(1, len(ps) + 1) * bonf
        try:
            fdr = k[ps < k][-1]
        except IndexError:
            fdr = 0

        temp_df["w"] = temp_df.group.apply(lambda x: groups[x])
        temp_df["fdr"] = temp_df["pvalue"] < fdr

        svh_dfs.append(temp_df)  # .query('fdr'))

        s_groups_order = temp_df.query("fdr").group.tolist()

        s_groups.extend(s_groups_order)

    return pd.concat(svh_dfs)


def _planted(n, num_cores, core_size, repeats, noise, seed):
    """Random noise hyperedges plus ``num_cores`` groups of ``core_size`` nodes that
    each occur ``repeats`` times: the repeated cores are what get validated."""
    r = random.Random(seed)
    edges = [tuple(sorted(r.sample(range(n), core_size))) for _ in range(num_cores)]
    weights = [repeats] * num_cores
    for _ in range(noise):
        edges.append(tuple(sorted(r.sample(range(n), r.choice((2, 3, 4))))))
        weights.append(1)
    return Hypergraph(edges, weighted=True, weights=weights)


def _timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return time.perf_counter() - start, result


def _assert_same(new, old):
    pd.testing.assert_frame_equal(new, old)


# Both versions return the same table.
@pytest.mark.parametrize("num_cores", [0, 5, 40])
@pytest.mark.parametrize("core_size", [3, 5])
@pytest.mark.parametrize("repeats", [1, 4, 12])
def test_new_matches_old_planted(num_cores, core_size, repeats):
    h = _planted(150, num_cores, core_size, repeats, noise=300, seed=num_cores)
    _assert_same(get_svc(h, max_order=core_size), _get_svc_old(h, max_order=core_size))


@pytest.mark.parametrize("min_order, max_order", [(2, 2), (2, 3), (3, 5), (2, None)])
@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.5])
def test_new_matches_old_orders_and_alpha(min_order, max_order, alpha):
    h = _planted(100, 20, 5, 6, noise=200, seed=1)
    kwargs = dict(min_order=min_order, max_order=max_order, alpha=alpha)
    _assert_same(get_svc(h, **kwargs), _get_svc_old(h, **kwargs))


@pytest.mark.parametrize("seed", range(5))
def test_new_matches_old_unweighted_random(seed):
    r = random.Random(seed)
    h = Hypergraph([tuple(r.sample(range(60), r.choice((2, 3, 4)))) for _ in range(200)])
    _assert_same(get_svc(h, max_order=4), _get_svc_old(h, max_order=4))


def test_planted_cores_are_validated():
    # Guards the speed comparison: it only means something if groups validate, so
    # that the skipped sub-groups (the list/set being compared) are not empty.
    h = _planted(300, 50, 5, 12, noise=300, seed=0)
    svc = get_svc(h, max_order=5)
    assert svc[svc.fdr].group.map(len).eq(5).sum() >= 45


# Speed: both versions on the same input. A ratio, not a fixed time limit, so it
# holds on slow and fast machines alike.
def test_new_is_faster_than_old():
    h = _planted(1000, 200, 6, 8, noise=1000, seed=0)
    old_s, old_res = _timed(_get_svc_old, h, max_order=6)
    new_s, new_res = _timed(get_svc, h, max_order=6)
    _assert_same(new_res, old_res)
    speedup = old_s / new_s
    print(f"old {old_s:.2f}s, new {new_s:.2f}s, {speedup:.0f}x")
    assert speedup > 5, f"old {old_s:.2f}s, new {new_s:.2f}s: only {speedup:.1f}x"


if __name__ == "__main__":
    print(
        f"{'cores':>6} {'size':>5} {'validated':>9} {'old (s)':>9} "
        f"{'new (s)':>9} {'speedup':>8}"
    )
    for num_cores, core_size in [(50, 5), (100, 6), (200, 6), (400, 6)]:
        h = _planted(1000, num_cores, core_size, 8, noise=1000, seed=0)
        old_s, old_res = _timed(_get_svc_old, h, max_order=core_size)
        new_s, new_res = _timed(get_svc, h, max_order=core_size)
        _assert_same(new_res, old_res)
        print(
            f"{num_cores:>6} {core_size:>5} {int(new_res.fdr.sum()):>9} "
            f"{old_s:>9.2f} {new_s:>9.2f} {old_s / new_s:>7.0f}x"
        )
