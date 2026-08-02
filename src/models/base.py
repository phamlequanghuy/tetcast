"""Forecasting model interface.

Every model in this framework is a self-contained plugin that subclasses
``BaseForecaster`` and shares one interface, so the backtest/auto-select layer
can drive any model uniformly.

Contract:
- ``fit(y, X=None)`` trains on a target series ``y`` and optional exogenous
  features ``X`` (which include Tet features / holiday regressors). Returns
  ``self``.
- ``predict(horizon, X=None)`` returns exactly ``horizon`` future points.
  A model MUST NOT use future data to produce a forecast, and MUST be fit
  before predict is called (otherwise it raises ``NotFittedError``).
- Metadata: ``name`` (registry key), ``tier`` (1-4), and ``requires_exog``
  (whether the model needs exogenous features such as the Tet regressor).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class NotFittedError(Exception):
    """Raised when ``predict`` is called before the model has been fit."""


class BaseForecaster(ABC):
    """Abstract base class all forecasters implement.

    Subclasses set the ``name`` / ``tier`` / ``requires_exog`` class
    attributes and implement ``fit`` and ``predict``.
    """

    name: str = "base"
    tier: int = 0
    requires_exog: bool = False

    def __init__(self) -> None:
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Whether ``fit`` has completed successfully."""
        return self._is_fitted

    def _check_is_fitted(self) -> None:
        """Raise ``NotFittedError`` if the model has not been fit yet."""
        if not self._is_fitted:
            raise NotFittedError(
                f"{self.name!r} must be fit before calling predict()."
            )

    @abstractmethod
    def fit(self, y: Any, X: Optional[Any] = None) -> "BaseForecaster":
        """Train the model.

        Args:
            y: 1-D target series (pandas Series or array-like).
            X: Optional exogenous features aligned to ``y`` (e.g. Tet features).

        Returns:
            ``self`` to allow chaining.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        """Forecast the next ``horizon`` points.

        Args:
            horizon: Number of future points to predict (>= 1).
            X: Optional exogenous features for the forecast horizon. Required
                when ``requires_exog`` is True.

        Returns:
            An array/Series of length ``horizon``. Must not use future data.
        """
        raise NotImplementedError
