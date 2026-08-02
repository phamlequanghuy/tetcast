"""Strict unit tests for the bias-control module."""

import numpy as np
import pytest

from src.calendar.features import PHASE_NORMAL, PHASE_TET_HOLIDAY
from src.evaluation.bias_correction import (
    REGION_NON_TET,
    REGION_OVERALL,
    REGION_TET,
    apply_correction,
    bias_warnings,
    learn_bias_correction,
    measure_bias,
)


# --- measure_bias: sign ------------------------------------------------------
def test_measure_bias_positive_when_over_forecast() -> None:
    # forecast > actual -> bias = sum(f-a)/sum(a) = 40/200 = +0.2.
    result = measure_bias([100, 100], [120, 120], threshold=0.10)
    assert result[REGION_OVERALL]["bias"] == pytest.approx(0.2)
    assert result[REGION_OVERALL]["exceeds_threshold"] is True


def test_measure_bias_negative_when_under_forecast() -> None:
    result = measure_bias([100, 100], [80, 80], threshold=0.10)
    assert result[REGION_OVERALL]["bias"] == pytest.approx(-0.2)


def test_measure_bias_within_threshold_not_flagged() -> None:
    # bias = 10/200 = 0.05 < 0.10.
    result = measure_bias([100, 100], [105, 105], threshold=0.10)
    assert result[REGION_OVERALL]["exceeds_threshold"] is False


# --- measure_bias: Tet vs non-Tet split --------------------------------------
def test_bias_split_isolates_tet_region() -> None:
    """Model balanced on normal days but under-forecasting Tet -> only Tet flagged."""
    phases = [PHASE_NORMAL, PHASE_NORMAL, PHASE_TET_HOLIDAY, PHASE_TET_HOLIDAY]
    actual = [100, 100, 100, 100]
    forecast = [100, 100, 80, 80]  # normal exact, Tet under by 20%
    result = measure_bias(actual, forecast, tet_features=phases, threshold=0.10)

    assert result[REGION_NON_TET]["bias"] == pytest.approx(0.0)
    assert result[REGION_NON_TET]["exceeds_threshold"] is False
    assert result[REGION_TET]["bias"] == pytest.approx(-0.2)
    assert result[REGION_TET]["exceeds_threshold"] is True


def test_measure_bias_without_tet_features_is_overall_only() -> None:
    result = measure_bias([100, 100], [90, 90], threshold=0.10)
    assert REGION_OVERALL in result
    assert REGION_TET not in result
    assert REGION_NON_TET not in result


# --- learn + apply reduces bias ----------------------------------------------
def test_learn_and_apply_removes_known_bias() -> None:
    """Forecast consistently 20% low -> correction brings post-fix bias to ~0."""
    past_actual = [100.0] * 10
    past_forecast = [80.0] * 10  # under by 20%
    correction = learn_bias_correction({"actual": past_actual, "forecast": past_forecast})
    # mean(100)/mean(80) = 1.25.
    assert correction.factor_overall == pytest.approx(1.25)

    future_forecast = [80.0, 80.0]
    corrected = apply_correction(future_forecast, None, correction)
    # If the future actual is also 100, bias is now ~0.
    assert measure_bias([100, 100], corrected)[REGION_OVERALL]["bias"] == pytest.approx(0.0)


def test_learn_per_region_factors() -> None:
    phases = [PHASE_NORMAL, PHASE_NORMAL, PHASE_TET_HOLIDAY, PHASE_TET_HOLIDAY]
    actual = [100.0, 100.0, 100.0, 100.0]
    forecast = [100.0, 100.0, 80.0, 80.0]
    correction = learn_bias_correction(
        {"actual": actual, "forecast": forecast}, tet_features=phases
    )
    assert correction.has_regions is True
    assert correction.factor_non_tet == pytest.approx(1.0)
    assert correction.factor_tet == pytest.approx(1.25)


# --- NO-LEAKAGE (most important) ---------------------------------------------
def test_no_leakage_correction_depends_only_on_past() -> None:
    """The factor is fixed by PAST data; apply uses it on a separate future set
    and never touches future actuals (apply_correction takes no actuals)."""
    past = {"actual": [100.0, 100.0, 100.0], "forecast": [80.0, 80.0, 80.0]}
    correction = learn_bias_correction(past)  # factor = 1.25 from the past only

    future_forecast = np.array([40.0, 200.0])
    corrected = apply_correction(future_forecast, None, correction)
    # Corrected == future_forecast * past-derived factor, regardless of any
    # future actual (which is never provided to apply_correction).
    assert corrected.tolist() == pytest.approx([50.0, 250.0])


def test_no_leakage_apply_signature_takes_no_actual() -> None:
    import inspect

    params = list(inspect.signature(apply_correction).parameters)
    assert "actual" not in params  # cannot consume the values it will correct


# --- Warnings ----------------------------------------------------------------
def test_warning_fires_when_threshold_exceeded() -> None:
    phases = [PHASE_NORMAL, PHASE_NORMAL, PHASE_TET_HOLIDAY, PHASE_TET_HOLIDAY]
    result = measure_bias(
        [100, 100, 100, 100], [100, 100, 80, 80], tet_features=phases, threshold=0.10
    )
    warnings = bias_warnings(result, model_name="HoltWinters")
    tet_warnings = [w for w in warnings if w.region == REGION_TET]
    assert len(tet_warnings) == 1
    assert "under-forecast" in tet_warnings[0].message
    assert "HoltWinters" in tet_warnings[0].message
    # The balanced non-Tet region must NOT produce a warning.
    assert not any(w.region == REGION_NON_TET for w in warnings)


def test_no_warning_when_within_threshold() -> None:
    result = measure_bias([100, 100], [103, 103], threshold=0.10)
    assert bias_warnings(result) == []


# --- apply_correction: clip + no mutation ------------------------------------
def test_apply_correction_clips_non_negative() -> None:
    from src.evaluation.bias_correction import BiasCorrection

    corrected = apply_correction([-5.0, 100.0], None, BiasCorrection(factor_overall=1.0))
    assert corrected.tolist() == [0.0, 100.0]


def test_apply_correction_does_not_mutate_input() -> None:
    from src.evaluation.bias_correction import BiasCorrection

    forecast = np.array([80.0, 80.0])
    snapshot = forecast.copy()
    _ = apply_correction(forecast, None, BiasCorrection(factor_overall=1.25))
    assert np.array_equal(forecast, snapshot)


# --- Edge cases --------------------------------------------------------------
def test_zero_bias_correction_is_identity() -> None:
    past = {"actual": [100.0, 100.0], "forecast": [100.0, 100.0]}
    correction = learn_bias_correction(past)
    assert correction.factor_overall == pytest.approx(1.0)
    out = apply_correction([100.0, 200.0], None, correction)
    assert out.tolist() == pytest.approx([100.0, 200.0])


def test_short_data_does_not_crash() -> None:
    correction = learn_bias_correction({"actual": [100.0], "forecast": [50.0]})
    out = apply_correction([50.0], None, correction)
    assert out.shape == (1,)
    assert np.all(np.isfinite(out))


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        measure_bias([], [])
