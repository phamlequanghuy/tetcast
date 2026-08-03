"""Tests for sell-in vs sell-out semantics.

CLAUDE.md is explicit that the two are forecast differently. These tests pin
the two things that make that true in code: the Tet phase windows actually
differ, and sell-in carries a channel-stocking warning.
"""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from src.calendar.features import (
    DEFAULT_PHASE_WINDOWS,
    PHASE_NORMAL,
    PHASE_POST_TET_COLLAPSE,
    PHASE_PRE_TET_BUILDUP,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
    TetPhaseWindows,
    add_tet_features,
    load_phase_windows,
    tet_phase,
)
from src.ingestion.data_type import (
    CODE_CHANNEL_STOCKING,
    CODE_DATA_TYPE,
    CODE_UNKNOWN_DATA_TYPE,
    DEFAULT_DATA_TYPE,
    SELL_IN,
    SELL_OUT,
    data_type_messages,
    load_data_type,
    normalize_data_type,
)
from src.ingestion.validator import LEVEL_WARNING, messages_with_code

TET_2025 = datetime.date(2025, 1, 29)


def _days_before_tet(days: int) -> datetime.date:
    return TET_2025 - datetime.timedelta(days=days)


# --- Data-type resolution ----------------------------------------------------
def test_load_data_type_reads_project_config() -> None:
    """The shipped config must declare a valid data type."""
    assert load_data_type() in (SELL_IN, SELL_OUT)


def test_config_file_is_actually_read_not_just_defaulted(tmp_path) -> None:
    """The config must decide the answer, not merely fail to override it.

    Mutation testing exposed this: EVERY way of breaking config reading —
    inverting the exists() check, corrupting the open mode, the yaml fallback,
    the dictionary key — made this function return DEFAULT_DATA_TYPE, and the
    only test asserted the result was "one of the valid types". Since the
    shipped config happens to say sell_in, which IS the default, all of those
    passed. A user setting sell_out could have been silently ignored and
    nothing would have failed.

    Asking for the NON-default value is what makes the read observable.
    """
    path = tmp_path / "config.yaml"
    path.write_text("data_type: sell_out\n", encoding="utf-8")
    assert load_data_type(path) == SELL_OUT
    assert SELL_OUT != DEFAULT_DATA_TYPE, "this test is vacuous if they match"


def test_default_config_path_points_at_the_shipped_config() -> None:
    """A wrong default path degrades silently to the default data type.

    The same blind spot as above, one level up: if the default path were built
    wrongly the file would simply not be found and the default returned. Since
    session 33 that path lives in ``src.config_io`` — one place for all
    loaders — so this asserts it there rather than on a per-module constant
    that no longer exists.
    """
    from src.config_io import CONFIG_PATH

    assert CONFIG_PATH.exists(), f"{CONFIG_PATH} does not exist"
    assert CONFIG_PATH.name == "config.yaml"
    assert CONFIG_PATH.parent.name == "config"


def test_constants_have_their_documented_literal_values() -> None:
    """Pin the literals, not just the symbols.

    Tests that compare against the constant itself cannot detect a change to
    it — both sides move together. The message CODES in particular are a
    machine-readable contract the UI and any dashboard filter on.
    """
    assert SELL_IN == "sell_in"
    assert SELL_OUT == "sell_out"
    assert DEFAULT_DATA_TYPE == "sell_in"
    assert CODE_DATA_TYPE == "DATA_TYPE"
    assert CODE_CHANNEL_STOCKING == "CHANNEL_STOCKING_DISTORTION"
    assert CODE_UNKNOWN_DATA_TYPE == "UNKNOWN_DATA_TYPE"


def test_the_info_message_names_the_data_type_in_force() -> None:
    """The label must match the resolved type, not merely exist.

    The ternary choosing "sell-in ..." vs "sell-out ..." could be inverted (or
    the label dropped entirely) without any test noticing, so a sell-in run
    could tell the planner it was forecasting sell-out — precisely the
    mislabelling this module exists to prevent.
    """
    sell_in_msg = messages_with_code(data_type_messages(SELL_IN), CODE_DATA_TYPE)[0]
    assert "sell-in" in sell_in_msg.message
    assert "sell-out" not in sell_in_msg.message

    sell_out_msg = messages_with_code(data_type_messages(SELL_OUT), CODE_DATA_TYPE)[0]
    assert "sell-out" in sell_out_msg.message


@pytest.mark.parametrize(
    "raw,expected",
    [("sell_in", SELL_IN), ("SELL_OUT", SELL_OUT), ("sell-in", SELL_IN)],
)
def test_normalize_accepts_case_and_dash_variants(raw: str, expected: str) -> None:
    assert normalize_data_type(raw) == (expected, True)


@pytest.mark.parametrize("raw", ["shipments", "", None, 42])
def test_normalize_rejects_unknown_values(raw: object) -> None:
    """Unknown input falls back to the default and is reported as unrecognized."""
    value, recognized = normalize_data_type(raw)
    assert value == DEFAULT_DATA_TYPE
    assert recognized is False


def test_unknown_data_type_warns_instead_of_silently_mislabelling() -> None:
    messages = data_type_messages("shipments")
    assert messages_with_code(messages, CODE_UNKNOWN_DATA_TYPE)


# --- The behavioural difference ---------------------------------------------
def test_sell_in_warns_about_channel_stocking() -> None:
    """Sell-in must carry the channel-stocking caveat; sell-out must not."""
    sell_in = messages_with_code(data_type_messages(SELL_IN), CODE_CHANNEL_STOCKING)
    assert sell_in and sell_in[0].level == LEVEL_WARNING

    assert not messages_with_code(
        data_type_messages(SELL_OUT), CODE_CHANNEL_STOCKING
    )
    assert messages_with_code(data_type_messages(SELL_OUT), CODE_DATA_TYPE)


def test_sell_in_windows_lead_sell_out_windows() -> None:
    """Distributors buy before consumers, so every sell-in window starts earlier."""
    sell_in = load_phase_windows(SELL_IN)
    sell_out = load_phase_windows(SELL_OUT)

    assert sell_in.buildup_start < sell_out.buildup_start
    assert sell_in.peak_start < sell_out.peak_start
    assert sell_in.peak_end < sell_out.peak_end
    # ...and the post-Tet dead zone lasts longer, because the channel is full.
    assert sell_in.collapse_end > sell_out.collapse_end


def test_same_date_gets_different_phase_under_each_profile() -> None:
    """The whole point: one date, two data types, two phases.

    Eight weeks before Tet, distributors are in their ordering buildup while
    consumers have not started buying yet.
    """
    date = _days_before_tet(56)
    assert tet_phase(date, SELL_IN) == PHASE_PRE_TET_BUILDUP
    assert tet_phase(date, SELL_OUT) == PHASE_NORMAL


def test_sell_out_profile_matches_the_module_defaults() -> None:
    """Sell-out keeps the CLAUDE.md domain windows, so old behavior is intact."""
    assert load_phase_windows(SELL_OUT) == DEFAULT_PHASE_WINDOWS


@pytest.mark.parametrize(
    "days_before,expected",
    [
        (90, PHASE_NORMAL),               # before the Tet programs open
        (84, PHASE_PRE_TET_BUILDUP),      # 12 weeks: first orders land
        (43, PHASE_PRE_TET_BUILDUP),
        (42, PHASE_PRE_TET_PEAK),         # 6 weeks: order-taking peak
        (15, PHASE_PRE_TET_PEAK),
        (14, PHASE_TET_HOLIDAY),          # stocked; ordering stops early
    ],
)
def test_sell_in_phase_boundaries_are_exact(days_before: int, expected: str) -> None:
    """Off-by-one at a phase edge silently mislabels a whole period."""
    assert tet_phase(_days_before_tet(days_before), SELL_IN) == expected


def test_sell_in_post_tet_collapse_runs_six_weeks() -> None:
    windows = load_phase_windows(SELL_IN)
    assert windows.phase_for(42) == PHASE_POST_TET_COLLAPSE
    assert windows.phase_for(43) == PHASE_NORMAL


# --- Config robustness -------------------------------------------------------
def test_missing_config_falls_back_to_defaults(tmp_path) -> None:
    assert load_phase_windows(SELL_IN, tmp_path / "nope.yaml") == DEFAULT_PHASE_WINDOWS
    assert load_data_type(tmp_path / "nope.yaml") == DEFAULT_DATA_TYPE


def test_partial_config_keeps_defaults_for_missing_keys(tmp_path) -> None:
    """A half-written profile must not produce incoherent windows."""
    path = tmp_path / "config.yaml"
    path.write_text(
        "data_type: sell_out\ntet_phase_windows:\n  sell_out:\n    buildup_start: -60\n",
        encoding="utf-8",
    )
    windows = load_phase_windows(SELL_OUT, path)
    assert windows.buildup_start == -60
    assert windows.buildup_end == DEFAULT_PHASE_WINDOWS.buildup_end
    assert windows.collapse_end == DEFAULT_PHASE_WINDOWS.collapse_end


def test_add_tet_features_honours_the_profile() -> None:
    """The profile must reach the DataFrame path, not just the scalar one."""
    df = pd.DataFrame({"date": [_days_before_tet(56)]})
    assert add_tet_features(df, "date", SELL_IN)["tet_phase"][0] == PHASE_PRE_TET_BUILDUP
    assert add_tet_features(df, "date", SELL_OUT)["tet_phase"][0] == PHASE_NORMAL
    # Default (no profile) stays sell-out — backward compatible.
    assert add_tet_features(df, "date")["tet_phase"][0] == PHASE_NORMAL


def test_custom_windows_object_is_accepted_directly() -> None:
    windows = TetPhaseWindows(buildup_start=-5, buildup_end=-1)
    assert tet_phase(_days_before_tet(3), windows) == PHASE_PRE_TET_BUILDUP
    assert tet_phase(_days_before_tet(30), windows) == PHASE_NORMAL
