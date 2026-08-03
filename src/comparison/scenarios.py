"""Run the engine several ways and keep the results side by side.

A demand plan is a decision, and a decision needs alternatives. Planners do not
ask "what is the forecast" so much as "how much does it move if we run the
promo", "what if we don't trust the COVID years", "how different would SARIMAX
say it is". One number answers none of those.

A ``Scenario`` is a NAME plus the ``run_forecast`` arguments that make it
different. This module runs each one and collects the results; everything about
how they are then laid out and summarized lives in ``comparison.report``, and
the forecasting itself stays in ``pipeline`` — nothing here re-implements any
of it.

One scenario failing must not lose the others: a scenario blocked by the
ingestion gate, or one that raises, is recorded as failed and the rest still
produce a comparison.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import pandas as pd

from src.licensing import FEATURE_COMPARISON, licensed_operation
from src.models.registry import MODEL_REGISTRY
from src.pipeline import run_forecast

_log = logging.getLogger(__name__)

# Column that identifies which scenario a row came from.
COL_SCENARIO = "scenario"


@dataclass(frozen=True)
class Scenario:
    """One named way of running the forecast.

    Attributes:
        name: Unique, human-readable label. It becomes a column header in the
            side-by-side report, so it should read well in Excel.
        description: Why this scenario exists — shown in the report so a reader
            months later knows what "Case B" meant.
        params: ``run_forecast`` keyword arguments that make this scenario
            different (``candidate_models``, ``overrides``, ``excluded_years``,
            ``data_type``, ``tet_weight``, ``future_drivers``, ...). Anything
            not set here falls back to the shared arguments.
    """

    name: str
    description: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioRun:
    """The outcome of one scenario.

    ``result`` is the raw ``run_forecast`` dict. ``failed`` covers both a
    blocked input gate and an unexpected exception, with ``error`` explaining
    which — a scenario that produced no forecast must never be silently
    reported as zero demand.
    """

    scenario: Scenario
    result: Optional[dict[str, Any]] = None
    failed: bool = False
    error: str = ""

    @property
    def name(self) -> str:
        return self.scenario.name

    @property
    def forecast(self) -> pd.DataFrame:
        """This scenario's forecast, or an empty frame when it failed."""
        if self.result is None:
            return pd.DataFrame()
        return self.result["forecast"]


@dataclass
class ComparisonRun:
    """All scenario outcomes from one comparison."""

    runs: list[ScenarioRun]

    @property
    def succeeded(self) -> list[ScenarioRun]:
        return [run for run in self.runs if not run.failed]

    @property
    def failed(self) -> list[ScenarioRun]:
        return [run for run in self.runs if run.failed]

    def by_name(self, name: str) -> Optional[ScenarioRun]:
        for run in self.runs:
            if run.name == name:
                return run
        return None


def _run_forecast_parameters() -> set[str]:
    """Keyword arguments ``run_forecast`` actually accepts."""
    return {
        name
        for name, param in inspect.signature(run_forecast).parameters.items()
        if param.kind
        in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
        and name != "raw"
    }


def validate_scenarios(
    scenarios: Sequence[Scenario], reserved_names: Iterable[str] = ()
) -> None:
    """Reject scenario definitions that would produce a misleading report.

    Every check here guards against a comparison that LOOKS fine but is not:

    - An unknown parameter name is the dangerous one. ``run_forecast`` would
      reject it anyway, but a silently-ignored typo (``excluded_year``) would
      make the scenario identical to the baseline, and the planner would read
      "no difference" as a finding rather than a bug.
    - An unknown MODEL name is worse still, because nothing downstream raises:
      the selector treats a failing candidate as one to skip and falls back to
      moving average, so a mistyped ``candidate_models`` yields a perfectly
      valid-looking forecast under the wrong label. In a report whose whole
      purpose is comparing models, that reads as "these two models agree".
    - Duplicate names collide into one column in the side-by-side report,
      quietly hiding a scenario.
    - A name matching a key column (``date``, ``sku``, ...) would overwrite it.

    Raises:
        ValueError: On an empty list, a duplicate/blank/reserved name, an
            unknown parameter, or an unknown model name.
    """
    if not scenarios:
        raise ValueError("At least one scenario is required.")

    allowed = _run_forecast_parameters()
    reserved = {str(name) for name in reserved_names}
    seen: set[str] = set()

    for scenario in scenarios:
        name = str(scenario.name).strip()
        if not name:
            raise ValueError("Scenario names must not be blank.")
        if name in seen:
            raise ValueError(
                f"Duplicate scenario name {name!r}; names must be unique "
                "because each becomes a column in the comparison."
            )
        if name in reserved:
            raise ValueError(
                f"Scenario name {name!r} collides with a key column "
                f"({', '.join(sorted(reserved))}); choose another name."
            )
        seen.add(name)

        unknown = sorted(set(scenario.params) - allowed)
        if unknown:
            raise ValueError(
                f"Scenario {name!r} sets unknown parameter(s): "
                f"{', '.join(unknown)}. Valid parameters are: "
                f"{', '.join(sorted(allowed))}."
            )

        bad_models = _unknown_models(scenario.params.get("candidate_models"))
        if bad_models:
            raise ValueError(
                f"Scenario {name!r} names unknown model(s): "
                f"{', '.join(bad_models)}. Registered models are: "
                f"{', '.join(sorted(MODEL_REGISTRY))}."
            )


def _unknown_models(candidate_models: Any) -> list[str]:
    """Model names in a candidate list that are not registered.

    Only a plain sequence of names is checked. A ``{name: factory}`` mapping is
    left alone: the selector calls those factories directly and never consults
    the registry, so the keys are free-form labels for custom models — vetting
    them would reject a supported usage.
    """
    if candidate_models is None or isinstance(candidate_models, Mapping):
        return []
    if isinstance(candidate_models, (str, bytes)):
        candidate_models = [candidate_models]
    try:
        listed = list(candidate_models)
    except TypeError:
        return []
    # Non-string entries are model factories, which the registry cannot vet.
    return sorted(
        {
            name
            for name in listed
            if isinstance(name, str) and name not in MODEL_REGISTRY
        }
    )


def run_scenarios(
    raw: Any,
    scenarios: Sequence[Scenario],
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    **shared: Any,
) -> ComparisonRun:
    """Run every scenario over the same source data.

    Args:
        raw: Raw transactions or a CSV path — the same input for all scenarios,
            so any difference in the output comes from the scenario itself.
        scenarios: The scenarios to run.
        progress_callback: Called before each scenario with
            ``(index, total, name)``.
        **shared: ``run_forecast`` arguments common to every scenario; a
            scenario's own ``params`` take precedence.

    Returns:
        A ``ComparisonRun``. Failures are recorded, never raised, so one bad
        scenario cannot destroy the whole comparison.

    Raises:
        ValueError: If the scenario definitions are invalid (see
            ``validate_scenarios``) — that is a caller mistake, caught before
            any expensive work starts.
        LicenseError: If a commercial build refuses the comparison. Raised
            BEFORE the first scenario, so an unlicensed comparison is one clear
            message rather than a report of failed scenarios.
    """
    validate_scenarios(scenarios)

    runs: list[ScenarioRun] = []
    total = len(scenarios)
    # ONE licensed operation for the whole comparison. A comparison answers a
    # single question ("how much does it move if..."), so it costs one run no
    # matter how many scenarios the planner ticked; the per-scenario
    # `run_forecast` calls inside verify without spending. Note the per-scenario
    # `except` below would otherwise swallow a LicenseError into a "failed
    # scenario", hiding the one message the customer needs to act on.
    with licensed_operation(FEATURE_COMPARISON):
        for index, scenario in enumerate(scenarios, start=1):
            if progress_callback is not None:
                progress_callback(index, total, scenario.name)

            params = {**shared, **dict(scenario.params)}
            try:
                result = run_forecast(raw, **params)
            except Exception as exc:  # noqa: BLE001 - one scenario must not kill the rest
                _log.warning("Scenario %r failed: %r", scenario.name, exc)
                runs.append(
                    ScenarioRun(scenario, failed=True,
                                error=f"{type(exc).__name__}: {exc}")
                )
                continue

            if result.get("blocked"):
                reasons = "; ".join(
                    str(getattr(err, "message", err)) for err in result.get("errors", [])
                )
                runs.append(
                    ScenarioRun(
                        scenario,
                        result=result,
                        failed=True,
                        error=f"Blocked by the input gate: {reasons}",
                    )
                )
                continue

            runs.append(ScenarioRun(scenario, result=result))

    return ComparisonRun(runs)


def model_scenarios(model_names: Sequence[str], **params: Any) -> list[Scenario]:
    """Scenarios that each force one model — "what would SARIMAX have said?".

    Auto-selection picks a winner per SKU, which is usually what you want but
    tells you nothing about how much the choice mattered. Forcing each model in
    turn shows the spread.
    """
    return [
        Scenario(
            name=name,
            description=f"Forecast with {name} for every SKU.",
            params={"candidate_models": [name], **params},
        )
        for name in model_names
    ]
