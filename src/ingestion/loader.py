"""Sales data loader.

Reads a company's sales CSV into a normalized DataFrame. The loader is
deliberately strict about *structure* (required columns must exist) but
lenient about *content* (bad dates are coerced to NaT, not raised) so the
validator (the INPUT GATE) can report content problems as graded warnings
rather than crashing the load.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Minimum columns every sales file must provide.
REQUIRED_COLUMNS: list[str] = ["date", "sku", "channel", "region", "quantity", "value"]


def load_sales_data(path: str | Path) -> pd.DataFrame:
    """Load and normalize a sales CSV file.

    Args:
        path: Path to the CSV file matching the standard template.

    Returns:
        A DataFrame with required columns first (date parsed to datetime),
        followed by any extra columns the file provided.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any required column is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sales data file not found: {path}")

    df = pd.read_csv(path)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
        )

    # Coerce dates: unparseable values become NaT for the validator to flag.
    # format="mixed" avoids pandas' "could not infer format" warning on
    # heterogeneous real-world date columns.
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")

    extra = [col for col in df.columns if col not in REQUIRED_COLUMNS]
    return df[REQUIRED_COLUMNS + extra]
