from __future__ import annotations

import pandas as pd
import pytest

from banknlp.data.preprocess import (
    build_label_mapping,
    labels_from_mapping,
    normalize_text,
    validate_columns,
)


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text("  My   card\nwas\tstolen  ") == "My card was stolen"


def test_label_mapping_round_trip() -> None:
    mapping = build_label_mapping(["a", "b", "c"])
    assert mapping["label_to_id"]["b"] == 1
    assert labels_from_mapping(mapping) == ["a", "b", "c"]


def test_validate_columns_reports_missing_columns() -> None:
    frame = pd.DataFrame({"text": ["hello"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_columns(frame)
