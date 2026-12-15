"""Tests of the delivered ranked list against the numbers that the reports give (README, 'Numbers to check').

The list is read from out/ranked_list.csv, or from the delivered ranked_list.xlsx. Small differences in the last decimals
are allowed, because the list holds rounded efforts and weights.
"""
import numpy as np
import pandas as pd
import pytest

from sq3_common import area_to_check

BANDS = ["0-5 %", "5-10 %", "10-20 %", "20-30 %", "30-100 %"]
RECORD = "NDFF record of a target plant"


def test_the_list_has_6511_unique_pieces_ranked_from_1(ranked):
    assert len(ranked) == 6511
    assert ranked["piece_id"].is_unique
    assert (ranked["rank"].to_numpy() == np.arange(1, 6512)).all()


def test_the_pieces_are_ordered_from_the_highest_score_down(ranked):
    assert (ranked["score"].diff().dropna() <= 1e-12).all()


def test_the_three_groups_of_pieces(ranked):
    n = ranked["ndff_status"].value_counts()
    assert n[RECORD] == 1021
    assert n["NDFF surveyed, no target plant"] == 2530
    assert n["no NDFF record (random sample)"] == 2960


def test_pieces_per_band(ranked):
    assert ranked["network_band"].value_counts().reindex(BANDS).tolist() == [738, 631, 961, 934, 3247]


def test_bands_follow_the_rank_and_the_cumulative_effort(ranked):
    order = ranked["network_band"].map({b: i for i, b in enumerate(BANDS)})
    assert order.is_monotonic_increasing
    cum = ranked["cum_effort_pct"]
    assert cum.is_monotonic_increasing and cum.iloc[-1] == pytest.approx(100.0, abs=0.01)
    edge = dict(zip(BANDS, [5, 10, 20, 30, 100]))
    for band, top in edge.items():                                      # a band ends where its share of the effort ends
        assert cum[ranked["network_band"] == band].max() <= top + 0.1


def test_cumulative_effort_can_be_recomputed_from_effort_and_weight(ranked):
    ew = (ranked["effort_m"] * ranked["pieces_represented"]).to_numpy(float)
    again = np.cumsum(ew) / ew.sum() * 100
    assert np.abs(again - ranked["cum_effort_pct"].to_numpy()).max() < 0.1


def test_share_of_recorded_positives_found_at_5_10_20_and_30_percent_effort(ranked):
    y = (ranked["ndff_status"] == RECORD).to_numpy(float)
    found = area_to_check(ranked["score"].to_numpy(), y, ranked["effort_m"].to_numpy(float),
                          ranked["pieces_represented"].to_numpy(float), [0.05, 0.10, 0.20, 0.30])
    assert found == pytest.approx([0.294, 0.430, 0.574, 0.694], abs=0.002)
    assert (found > np.array([0.05, 0.10, 0.20, 0.30]) + 0.2).all()      # far above random order


def test_effort_is_length_for_a_ditch_and_four_times_the_root_of_the_area_for_a_water_body(ranked):
    area = ranked["kind_label"].str.startswith("area")
    assert (ranked.loc[area, "effort_m"] - 4 * np.sqrt(ranked.loc[area, "area_m2"])).abs().max() <= 0.6
    assert (ranked.loc[~area, "effort_m"] - ranked.loc[~area, "length_m"]).abs().max() <= 0.6


def test_the_within_kind_rule_ranks_ditches_and_water_bodies_separately(ranked):
    for _, part in ranked.groupby("kind_label"):
        part = part.sort_values("rank")
        assert (part["rank_within_kind"].to_numpy() == np.arange(1, len(part) + 1)).all()
        order = part["band_within_kind"].map({b: i for i, b in enumerate(BANDS)})
        assert order.is_monotonic_increasing
        assert set(part["band_within_kind"]) == set(BANDS)             # every kind has pieces in every band


def test_the_per_block_sheet_adds_up_to_the_list(ranked, per_block):
    assert per_block["pieces_scored"].sum() == len(ranked)
    assert per_block["pieces_with_target_record"].sum() == (ranked["ndff_status"] == RECORD).sum()


def test_the_list_holds_no_observer_or_personal_columns(ranked):
    banned = ("observer", "waarnemer", "naam", "name", "email", "mail", "phone", "telefoon", "address", "adres")
    assert not [c for c in ranked.columns if any(b in c.lower() for b in banned)]
    expected = {"rank", "piece_id", "score", "network_band", "cum_effort_pct", "rank_within_kind", "band_within_kind", "kind_label",
                "water_type", "board", "width_class", "size_m", "length_m", "area_m2", "effort_m", "main_drainage", "block_id",
                "pieces_represented", "ndff_status", "lon", "lat", "x_rd", "y_rd", "pdok_id"}
    assert set(ranked.columns) == expected


def test_auc_against_surveyed_pieces_is_about_half(ranked):
    """The list cannot tell a piece with a plant from a surveyed piece without one: AUC 0.489 (same block, same size class)."""
    from sq3_common import size_class, weighted_auc
    kind = np.where(ranked["kind_label"].str.startswith("area"), "area", "line")
    stratum = ranked["block_id"] + "|" + pd.Series(size_class(kind, ranked["size_m"].to_numpy(float)), index=ranked.index)
    surveyed = ranked["ndff_status"].isin([RECORD, "NDFF surveyed, no target plant"]).to_numpy()
    y = (ranked["ndff_status"] == RECORD).to_numpy(int)
    auc = weighted_auc(ranked["score"].to_numpy()[surveyed], y[surveyed], np.ones(surveyed.sum()), stratum.to_numpy()[surveyed])
    assert auc == pytest.approx(0.489, abs=0.002)


def test_share_found_per_class_at_20_percent_effort_matches_the_report(ranked):
    """Table 5 of the Proof of Concept report: one list against ditches and water bodies ranked apart, per class."""
    first_three = ["0-5 %", "5-10 %", "10-20 %"]                        # the bands that together hold the first 20 % of the effort
    rec = ranked["ndff_status"] == RECORD
    area = ranked["kind_label"].str.startswith("area")
    line, wc = ~area, ranked["width_class"]
    classes = {"ponds and lakes": (area, 522, 0.81, 0.60), "ditches 3-6 m": (line & (wc == "3-6"), 219, 0.63, 0.88),
               "ditches 1.5-3 m": (line & (wc == "1.5-3"), 280, 0.10, 0.31), "all ditches": (line, 499, 0.33, 0.56),
               "all pieces": (area | line, 1021, 0.57, 0.58)}
    for name, (mask, n, one_list, apart) in classes.items():
        part = ranked[rec & mask]
        assert len(part) == n, name
        assert part["network_band"].isin(first_three).mean() == pytest.approx(one_list, abs=0.01), name
        assert part["band_within_kind"].isin(first_three).mean() == pytest.approx(apart, abs=0.01), name
