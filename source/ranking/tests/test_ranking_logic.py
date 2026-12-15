"""Tests of the rules that the ranking is built on (no data files needed).

They use small made-up tables, so every expected number can be worked out by hand.
Run from the ranking folder:  python -m pytest
"""
import numpy as np
import pandas as pd
import pytest

from sq3_common import (SEED, area_to_check, background_weights, balanced_folds, block_multiplicities, size_class, size_m,
                        structure, training_rows, weighted_auc)

POINTS = [0.05, 0.10, 0.20, 0.30]


def make_units(n_blocks=20):
    """20 blocks. The first blocks hold many positives, the last 10 hold none."""
    npos = [30, 20, 12, 9, 6, 5, 3, 2, 1, 1] + [0] * 10
    rows = []
    for i in range(n_blocks):
        b = f"{i}_80"
        rows += [dict(id=f"P{i}_{j}", block_id=b, source="positive", wc="1.5-3") for j in range(npos[i])]
        rows += [dict(id=f"S{i}_{j}", block_id=b, source="surveyed_negative", wc="1.5-3") for j in range(15)]
        rows += [dict(id=f"B{i}_{j}", block_id=b, source="background", wc="1.5-3" if j % 2 else "3-6") for j in range(10)]
    units = pd.DataFrame(rows)
    pop = pd.DataFrame([dict(block_id=f"{i}_80", wc=c, N=100) for i in range(n_blocks) for c in ("1.5-3", "3-6")])
    return units, pop


# ---------------------------------------------------------------- share of recorded positives found at x % of the effort
def test_perfect_ranking_finds_all_positives_early():
    n = 1000
    y = np.zeros(n)
    y[:100] = 1
    score = np.linspace(1, 0, n)
    found = area_to_check(score, y, np.ones(n), np.ones(n), POINTS)
    assert found == pytest.approx([0.5, 1.0, 1.0, 1.0])


def test_random_order_finds_about_the_share_of_effort():
    rng = np.random.default_rng(SEED)
    n = 20000
    y = (rng.random(n) < 0.05).astype(float)
    found = area_to_check(rng.random(n), y, np.ones(n), np.ones(n), POINTS)
    assert found == pytest.approx(POINTS, abs=0.04)


def test_worst_ranking_finds_nothing_early():
    n = 1000
    y = np.zeros(n)
    y[-100:] = 1
    found = area_to_check(np.linspace(1, 0, n), y, np.ones(n), np.ones(n), POINTS)
    assert found == pytest.approx([0, 0, 0, 0])


def test_effort_is_counted_in_metres_and_not_in_pieces():
    # the first piece is long and takes half of the effort; the positive is the second piece
    effort = np.array([50.0] + [5.0] * 10)
    y = np.zeros(11)
    y[1] = 1
    found = area_to_check(np.linspace(1, 0, 11), y, effort, np.ones(11), [0.2, 0.5, 0.6])
    assert found == pytest.approx([0, 0, 1])          # counted in pieces, 20 % of 11 pieces would already have reached it


def test_a_sample_piece_stands_for_many_pieces():
    # the first piece is a background piece that stands for 8 pieces, so it takes 80 % of the weighted effort
    y = np.array([0.0, 1.0, 0.0])
    found = area_to_check(np.array([0.9, 0.5, 0.1]), y, np.ones(3), np.array([8.0, 1.0, 1.0]), [0.5, 0.8, 0.9])
    assert found == pytest.approx([0, 0, 1])


# ---------------------------------------------------------------- AUC against surveyed pieces
def test_auc_is_one_when_positives_score_higher_and_zero_when_lower():
    x = np.array([0.9, 0.8, 0.2, 0.1])
    y = np.array([1, 1, 0, 0])
    s = np.zeros(4)
    assert weighted_auc(x, y, np.ones(4), s) == pytest.approx(1.0)
    assert weighted_auc(-x, y, np.ones(4), s) == pytest.approx(0.0)


def test_auc_is_half_for_ties():
    assert weighted_auc(np.full(4, 0.3), np.array([1, 1, 0, 0]), np.ones(4), np.zeros(4)) == pytest.approx(0.5)


def test_auc_only_compares_pieces_of_the_same_stratum():
    # in each stratum the positive beats the negative; across strata a positive (0.5) is below a negative (0.8)
    x = np.array([0.9, 0.8, 0.5, 0.4])
    y = np.array([1, 0, 1, 0])
    assert weighted_auc(x, y, np.ones(4), np.array(["a", "a", "b", "b"])) == pytest.approx(1.0)
    assert weighted_auc(x, y, np.ones(4), np.zeros(4)) == pytest.approx(0.75)


def test_auc_uses_the_weight_of_each_negative():
    x = np.array([0.5, 0.1, 0.9])                     # one positive, a low negative with weight 3, a high negative with weight 1
    y = np.array([1, 0, 0])
    w = np.array([1.0, 3.0, 1.0])
    assert weighted_auc(x, y, w, np.zeros(3)) == pytest.approx(0.75)


# ---------------------------------------------------------------- blocks: no piece is scored by a model that saw its block
def test_balanced_folds_cover_every_block_and_spread_the_positives():
    units, _ = make_units()
    blocks = sorted(units["block_id"].unique())
    fold = balanced_folds(units, blocks, 5)
    assert set(fold) == set(blocks)
    assert set(fold.values()) == set(range(5))
    npos = units[units["source"] == "positive"].groupby("block_id").size()
    load = np.zeros(5)
    for b, n in npos.items():
        load[fold[b]] += n
    assert (load > 0).all()                                            # every fold holds positives
    assert fold["0_80"] != fold["1_80"]                                # the two biggest blocks are not together
    empty = [b for b in blocks if b not in npos.index]
    assert sorted(np.bincount([fold[b] for b in empty], minlength=5)) == [2, 2, 2, 2, 2]


@pytest.mark.parametrize("mode", ["background", "surveyed"])
def test_a_held_out_block_never_reaches_the_training_rows(mode):
    units, pop = make_units()
    blocks = sorted(units["block_id"].unique())
    fold = balanced_folds(units, blocks, 5)
    for k in range(5):
        held = {b for b in blocks if fold[b] == k}
        train = [b for b in blocks if b not in held]
        idx, y, w = training_rows(units, pop, train, mode)
        used = set(units.loc[idx, "block_id"])
        assert used.isdisjoint(held)
        assert used <= set(train)
        assert y.sum() > 0 and (y == 0).sum() > 0
        assert w[y == 1].sum() == pytest.approx(w[y == 0].sum())      # positives and negatives weigh the same in total


def test_background_pieces_stand_for_the_whole_unlabelled_population():
    units, pop = make_units()
    blocks = sorted(units["block_id"].unique())[:6]
    w = background_weights(units, pop, blocks)
    wc = units.loc[w.index, "wc"]
    for cls, part in w.groupby(wc):
        assert part.sum() == pytest.approx(pop[pop["block_id"].isin(blocks) & (pop["wc"] == cls)]["N"].sum())


# ---------------------------------------------------------------- size, class and the bootstrap draws
def test_size_classes_split_at_the_documented_limits():
    kind = ["line"] * 5 + ["area"] * 4
    s = [2.9, 3.0, 3.1, 6.0, 7.0, 20, 30, 50, 100]
    assert list(size_class(kind, s)) == ["<=3", "<=3", "3-6", "3-6", ">6", "<30", "30-50", "50-100", ">=100"]


def test_size_is_the_width_of_a_line_and_the_root_of_the_area_of_an_area():
    out = size_m(["line", "area"], [2.0, np.nan], [np.nan, 10000.0])
    assert out == pytest.approx([2.0, 100.0])


def test_structure_has_kind_log_size_and_their_product():
    d = pd.DataFrame({"kind": ["line", "area"], "size_m": [2.0, 100.0]})
    assert structure(d) == pytest.approx(np.array([[0, np.log10(2), 0], [1, 2.0, 2.0]]))


def test_bootstrap_draws_are_reproducible_and_resample_whole_blocks():
    blocks = np.array([f"{i}_80" for i in range(18)])
    ub, m = block_multiplicities(blocks, n_draws=50, seed=1)
    ub2, m2 = block_multiplicities(blocks, n_draws=50, seed=1)
    assert (m == m2).all()
    assert (m.sum(axis=1) == len(ub)).all()                           # every draw has as many blocks as there are
    assert not (m == block_multiplicities(blocks, n_draws=50, seed=2)[1]).all()
