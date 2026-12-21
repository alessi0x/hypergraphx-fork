"""Tests for get_svh and get_svc p-values, comparing the current implementation with
the previous one.

Both functions compute one approximated p-value (a binomial survival function) per
tested hyperlink or group. The previous version made one scipy call per test, whose
fixed overhead dominated the run time; the current one computes all the p-values of
an order with one vectorized call (``_approximated_pvalues``). ``_get_svh_old`` and
``_get_svc_old`` below are the previous versions, copied verbatim (only renamed), so
both can be compared here: the tests check they return the same tables and that the
new ones are faster, and running this file as a script prints a timing table:

    PYTHONPATH=. python tests/filters/test_svh_svc_pvalues_old_vs_new.py
"""

import random
import time
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
import pytest
from scipy.special import binom

from hypergraphx import Hypergraph
from hypergraphx.filters.statistical_filters import (
    _approximated_pvalue,
    _approximated_pvalues,
    _get_bipartite_representation,
    get_svc,
    get_svh,
)

def _get_svh_old(
    hypergraph,
    max_order=10,
    alpha=0.01,
    mp: bool = False,
    n_jobs: int | None = None,
    max_tests_per_order: int | None = None,
):
    """
    Extract the Statistically Validated Hypergraph.

    Parameters
    -------------
    hypergraph:	Hypergraph
        Hypergraph object for which the SVH will be extracted.

    max_order:	int
        Maximum order of the hyperlinks to be tested

    alpha:		float
        Threshold of statistical significance for FDR validation.

    mp:			Bool (default: False)
        Specify whether to use multiprocessing or not.
    n_jobs:      int, optional
        Number of worker processes to use when `mp=True`. Defaults to `cpu_count()`.
    max_tests_per_order: int, optional
        Guardrail: maximum number of hypothesis tests per order. If exceeded, raises a ValueError.

    Returns
    -------------
    svh:		dict
        Dictionary where key is the order and value is a DataFrame with the result of validation. Each DataFrame is a Table with columns ['edge','pvalue','fdr'].
        'edge' contains all the hyperlinks (mapped as tuples) present in the hypergraph
        'pvalue' reports the pvalue
        'fdr' is a bool that is True if the hyperlink belongs to the SVH, False otherwise
    """

    df = _get_bipartite_representation(hypergraph)

    deg_set_b = df.groupby("b")["a"].count().reset_index()

    orders = deg_set_b.a.unique()
    orders = orders[(orders >= 2) & (orders <= max_order)]
    pvalues = {}

    for order in np.sort(orders):
        sub_deg = deg_set_b.query("a==@order").b.tolist()
        N = len(sub_deg)
        sub_edges = df.query("b in @sub_deg")
        tuples = (
            sub_edges.groupby("b")["a"]
            .apply(lambda x: tuple(sorted(x)))
            .unique()
            .tolist()
        )
        tuples_order = list(filter(lambda x: len(x) == order, tuples))
        neigh_set_a_sub = dict(
            sub_edges.groupby("a")["b"].apply(list).reset_index().values
        )

        tuples_params = [
            (
                len(
                    reduce(
                        lambda x, y: set(x).intersection(y),
                        [neigh_set_a_sub[node] for node in edge],
                    )
                ),
                N,
            )
            + tuple([len(neigh_set_a_sub[node]) for node in edge])
            for edge in tuples_order
        ]
        if max_tests_per_order is not None and len(tuples_params) > max_tests_per_order:
            raise ValueError(
                f"Too many hypothesis tests (order={order}): {len(tuples_params)} > {max_tests_per_order}. "
                "Reduce max_order, pre-filter your hypergraph, or increase max_tests_per_order."
            )

        if mp:
            p = Pool(processes=cpu_count() if n_jobs is None else n_jobs)
            pvalues[order] = dict(
                zip(tuples_order, p.map(_approximated_pvalue, tuples_params))
            )
            p.close()
        else:
            pvalues[order] = dict(
                zip(tuples_order, map(_approximated_pvalue, tuples_params))
            )

    svh = {}
    links = 0
    links_order = {}
    for order in sorted(pvalues):
        n_a = len(set(np.concatenate(list(pvalues[order].keys()))))
        n_possible = binom(n_a, order)
        bonf = alpha / n_possible

        temp_df = pd.DataFrame(pvalues[order].items())
        temp_df.columns = ["edge", "pvalue"]
        ps = np.sort(temp_df.pvalue)
        k = np.arange(1, len(ps) + 1) * bonf
        try:
            fdr = k[ps < k][-1]
        except:
            fdr = 0
        temp_df["fdr"] = temp_df["pvalue"] < fdr
        svh[order] = temp_df

    return svh


def _get_svc_old(
    hypergraph,
    min_order=2,
    max_order=None,
    alpha=0.01,
    mp: bool = False,
    n_jobs: int | None = None,
    max_groups: int | None = None,
):
    """
    Extract the Statistically Validated Cores.

    Parameters
    -------------
    hypergraph:	Hypergraph
        Hypergraph object for which the SVS will be extracted.

    min_order:	int
        Minimum size of the hyperlinks to be tested

    max_order:	int
        Maximum size of the hyperlinks to be tested

    alpha:		float
        Threshold of statistical significance for FDR validation.
    mp:         bool (default: False)
        Specify whether to use multiprocessing or not.
    n_jobs:     int, optional
        Number of worker processes to use when `mp=True`. Defaults to `cpu_count()`.
    max_groups: int, optional
        Guardrail: maximum number of groups tested per order. If exceeded, raises a ValueError.

    Returns
    -------------
    svs:		DataFrame
        The DataFrame is a Table with columns ['edge','pvalue','fdr'].
        'group' contains all the cores (mapped as tuples) tested in the hypergraph
        'pvalue' reports the pvalue
        'fdr' is a bool that is True if the core has been validated, False otherwise
    """
    df = _get_bipartite_representation(hypergraph)

    observables = df.groupby("b")["a"].apply(lambda x: tuple(sorted(x))).tolist()

    if max_order:
        max_order = min(max_order, max(map(len, observables)))
    else:
        max_order = max(map(len, observables))

    s_groups = []
    # neigh_set_a_sub = dict(df.groupby("a")["b"].apply(list).reset_index().values)
    N = df.b.nunique()
    na = df.a.nunique()

    svh_dfs = []

    for order in list(range(min_order, max_order + 1))[::-1]:
        # A set: every candidate group below is checked against it.
        drop = {g for group in s_groups for g in combinations(group, order)}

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


def _random_hypergraph(n, num_edges, sizes=(2, 3, 4), seed=0):
    r = random.Random(seed)
    return Hypergraph(
        [tuple(r.sample(range(n), r.choice(sizes))) for _ in range(num_edges)]
    )


def _planted(n, num_cores, core_size, repeats, noise, seed):
    """Random noise hyperedges plus ``num_cores`` groups of ``core_size`` nodes that
    each occur ``repeats`` times, so that some tests come out significant."""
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


def _assert_same_svh(new, old):
    assert list(new) == list(old)
    for order in old:
        pd.testing.assert_frame_equal(new[order], old[order])


def _assert_same_svc(new, old):
    pd.testing.assert_frame_equal(new, old)


# The vectorized p-values equal the per-test ones, bit for bit.
@pytest.mark.parametrize("order", range(2, 9))
@pytest.mark.parametrize("seed", range(5))
def test_pvalues_match_per_test_pvalue(order, seed):
    r = random.Random(order * 100 + seed)
    params = []
    for _ in range(300):
        n = r.randint(1, 10 ** r.randint(1, 6))
        ns = [r.randint(0, n) for _ in range(order)]
        params.append((r.randint(0, min(ns)), n) + tuple(ns))
    old = np.array([_approximated_pvalue(t) for t in params])
    np.testing.assert_array_equal(np.asarray(_approximated_pvalues(params)), old)


def test_pvalues_edge_cases():
    params = [
        (0, 10, 3, 4),  # no co-occurrence: p-value 1
        (3, 3, 3, 3),  # always together
        (1, 1, 1, 1),  # a single hyperedge
        (5, 1000, 1000, 1000),  # nodes in every hyperedge
        (1, 1000, 0, 7),  # a node in no hyperedge of this order
    ]
    old = np.array([_approximated_pvalue(t) for t in params])
    np.testing.assert_array_equal(np.asarray(_approximated_pvalues(params)), old)
    assert list(_approximated_pvalues([])) == []


# get_svh: both versions return the same tables.
@pytest.mark.parametrize("n, num_edges", [(30, 60), (200, 800), (1000, 4000)])
@pytest.mark.parametrize("sizes", [(2,), (3,), (2, 3, 4), (2, 5, 8)])
def test_svh_new_matches_old(n, num_edges, sizes):
    h = _random_hypergraph(n, num_edges, sizes, seed=n + len(sizes))
    _assert_same_svh(get_svh(h, max_order=8), _get_svh_old(h, max_order=8))


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.5])
@pytest.mark.parametrize("max_order", [2, 3, 10])
def test_svh_new_matches_old_planted(alpha, max_order):
    h = _planted(150, 30, 4, 6, noise=300, seed=1)
    kwargs = dict(max_order=max_order, alpha=alpha)
    _assert_same_svh(get_svh(h, **kwargs), _get_svh_old(h, **kwargs))


# get_svc: both versions return the same table.
@pytest.mark.parametrize("num_cores", [0, 5, 40])
@pytest.mark.parametrize("core_size", [3, 5])
@pytest.mark.parametrize("repeats", [1, 4, 12])
def test_svc_new_matches_old_planted(num_cores, core_size, repeats):
    h = _planted(150, num_cores, core_size, repeats, noise=300, seed=num_cores)
    kwargs = dict(max_order=core_size)
    _assert_same_svc(get_svc(h, **kwargs), _get_svc_old(h, **kwargs))


@pytest.mark.parametrize("min_order, max_order", [(2, 2), (2, 3), (3, 5), (2, None)])
@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.5])
def test_svc_new_matches_old_orders_and_alpha(min_order, max_order, alpha):
    h = _planted(100, 20, 5, 6, noise=200, seed=1)
    kwargs = dict(min_order=min_order, max_order=max_order, alpha=alpha)
    _assert_same_svc(get_svc(h, **kwargs), _get_svc_old(h, **kwargs))


def test_planted_cores_are_validated():
    # The comparisons above only mean something if some tests come out significant.
    h = _planted(150, 30, 4, 6, noise=300, seed=1)
    assert get_svh(h, max_order=4)[4].fdr.sum() >= 25
    assert get_svc(h, max_order=4).fdr.sum() >= 25


# Speed: both versions on the same input. A ratio, not a fixed time limit, so it
# holds on slow and fast machines alike.
SVH_CASE = dict(n=5000, num_edges=20000)
SVC_CASE = dict(n=1000, num_cores=200, core_size=6, repeats=8, noise=1000)
# Measured 2.6x (get_svh) and 4.0x (get_svc) on these cases; the new get_svc takes
# only ~0.03s here, so its bound leaves more room for timing noise.
SVH_MIN, SVC_MIN = 1.8, 2.0


def _speed_svh(n, num_edges):
    h = _random_hypergraph(n, num_edges, seed=0)
    old_s, old = _timed(_get_svh_old, h, max_order=4)
    new_s, new = _timed(get_svh, h, max_order=4)
    _assert_same_svh(new, old)
    return old_s, new_s, sum(len(df) for df in new.values())


def _speed_svc(n, num_cores, core_size, repeats, noise):
    h = _planted(n, num_cores, core_size, repeats, noise, seed=0)
    old_s, old = _timed(_get_svc_old, h, max_order=core_size)
    new_s, new = _timed(get_svc, h, max_order=core_size)
    _assert_same_svc(new, old)
    return old_s, new_s, len(new)


def test_svh_new_is_faster_than_old():
    old_s, new_s, tests = _speed_svh(**SVH_CASE)
    speedup = old_s / new_s
    print(f"get_svh, {tests} tests: old {old_s:.2f}s, new {new_s:.2f}s, {speedup:.1f}x")
    assert speedup > SVH_MIN, f"old {old_s:.2f}s, new {new_s:.2f}s: only {speedup:.2f}x"


def test_svc_new_is_faster_than_old():
    old_s, new_s, tests = _speed_svc(**SVC_CASE)
    speedup = old_s / new_s
    print(f"get_svc, {tests} tests: old {old_s:.2f}s, new {new_s:.2f}s, {speedup:.1f}x")
    assert speedup > SVC_MIN, f"old {old_s:.2f}s, new {new_s:.2f}s: only {speedup:.2f}x"


if __name__ == "__main__":
    print(
        f"{'function':>8} {'nodes':>6} {'edges':>6} {'tests':>6} "
        f"{'old (s)':>8} {'new (s)':>8} {'speedup':>8}"
    )
    for n, num_edges in [(1000, 4000), (5000, 20000), (20000, 80000)]:
        old_s, new_s, tests = _speed_svh(n, num_edges)
        print(
            f"{'get_svh':>8} {n:>6} {num_edges:>6} {tests:>6} "
            f"{old_s:>8.2f} {new_s:>8.2f} {old_s / new_s:>7.1f}x"
        )
    for num_cores in (50, 200, 800):
        case = dict(n=1000, num_cores=num_cores, core_size=6, repeats=8, noise=1000)
        old_s, new_s, tests = _speed_svc(**case)
        print(
            f"{'get_svc':>8} {case['n']:>6} {num_cores + case['noise']:>6} {tests:>6} "
            f"{old_s:>8.2f} {new_s:>8.2f} {old_s / new_s:>7.1f}x"
        )
