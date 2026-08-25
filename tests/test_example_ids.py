from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from banknlp.data.ids import align_by_example_id, attach_stable_ids


def test_stable_ids_repeat_and_survive_row_reordering() -> None:
    frame = pd.DataFrame(
        {
            "text": ["hello", "card stolen"],
            "label_id": [0, 1],
            "label_name": ["a", "b"],
            "split": ["train", "train"],
            "original_index": [10, 11],
        }
    )
    first = attach_stable_ids(frame)
    second = attach_stable_ids(frame.iloc[::-1])

    assert set(first["example_id"]) == set(second["example_id"])


def test_alignment_reorders_and_rejects_missing_or_duplicate_ids() -> None:
    values = np.asarray([[20], [10]])
    aligned = align_by_example_id(["a", "b"], ["b", "a"], values)
    assert aligned.tolist() == [[10], [20]]

    with pytest.raises(ValueError, match="mismatch"):
        align_by_example_id(["a", "b"], ["a", "c"], values)
    with pytest.raises(ValueError, match="Duplicate"):
        align_by_example_id(["a", "b"], ["a", "a"], values)


def test_alignment_can_select_a_shuffled_minibatch_from_a_full_cache() -> None:
    cache_ids = ["a", "b", "c", "d"]
    values = np.asarray([[10], [20], [30], [40]])

    selected = align_by_example_id(
        ["d", "b"], cache_ids, values, allow_extra=True
    )

    assert selected.tolist() == [[40], [20]]
    with pytest.raises(ValueError, match="missing"):
        align_by_example_id(["d", "missing"], cache_ids, values, allow_extra=True)
