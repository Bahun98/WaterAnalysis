"""Tests of scripts/draw_check_sample.py: the random sample of low-ranked pieces."""
import pandas as pd
import pytest

from draw_check_sample import LOW_BAND, NO_RECORD, RECORD, draw_sample


def small_list():
    rows = []
    for i in range(300):
        band = LOW_BAND if i >= 100 else "0-5 %"
        status = [RECORD, "NDFF surveyed, no target plant", NO_RECORD][i % 3]
        rows.append(dict(rank=i + 1, piece_id=f"U{i}", score=1 - i / 300, network_band=band, band_within_kind=band,
                         kind_label="line (ditch or stream)" if i % 2 else "area (pond, lake or wide water)",
                         block_id=f"{i % 7}_80", ndff_status=status, pieces_represented=1.0))
    return pd.DataFrame(rows)


def test_the_sample_has_the_asked_size_and_no_duplicates():
    s = draw_sample(small_list(), 40)
    assert len(s) == 40 and s["piece_id"].is_unique


def test_every_piece_is_low_ranked_and_none_has_a_target_record():
    s = draw_sample(small_list(), 60)
    assert (s["network_band"] == LOW_BAND).all()
    assert (s["ndff_status"] != RECORD).all()


def test_the_same_seed_gives_the_same_sample_and_another_seed_another_one():
    a, b, c = draw_sample(small_list(), 30, seed=5), draw_sample(small_list(), 30, seed=5), draw_sample(small_list(), 30, seed=6)
    assert a.equals(b)
    assert set(a["piece_id"]) != set(c["piece_id"])


def test_kind_and_no_record_filters():
    s = draw_sample(small_list(), 20, kind="line", only_no_record=True)
    assert s["kind_label"].str.startswith("line").all()
    assert (s["ndff_status"] == NO_RECORD).all()


def test_the_work_list_is_sorted_by_block_then_rank():
    s = draw_sample(small_list(), 50)
    assert s.equals(s.sort_values(["block_id", "rank"]).reset_index(drop=True))


def test_asking_for_more_pieces_than_exist_is_an_error():
    with pytest.raises(ValueError):
        draw_sample(small_list(), 10_000)


def test_on_the_delivered_list(ranked):
    s = draw_sample(ranked, 100)
    assert len(s) == 100
    assert (s["network_band"] == LOW_BAND).all() and (s["ndff_status"] != RECORD).all()
