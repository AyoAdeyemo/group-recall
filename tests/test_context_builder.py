
from datetime import datetime

import polars as pl
import pytest

from src.context.context_builder import assign_context_ids


def create_test_data():
    return pl.DataFrame({
        "message_id": [1, 2, 3, 4],
        "timestamp": [
            datetime(2026, 4, 27, 10, 0),
            datetime(2026, 4, 27, 10, 5),
            datetime(2026, 4, 27, 10, 50),
            datetime(2026, 4, 27, 10, 55),
        ],
        "sender": ["Amina", "Daniel", "Chika", "Amina"],
        "message": [
            "Where should we store documents?",
            "What about Google Drive?",
            "I agree.",
            "Let's use Google Drive.",
        ],
    })


def test_messages_within_time_gap_share_context():
    df = create_test_data()

    result = assign_context_ids(df, gap_minutes=30)

    assert result["context_id"][0] == result["context_id"][1]


def test_large_time_gap_creates_new_context():
    df = create_test_data()

    result = assign_context_ids(df, gap_minutes=30)

    assert result["context_id"][1] != result["context_id"][2]


def test_context_ids_are_sequential():
    df = create_test_data()

    result = assign_context_ids(df, gap_minutes=30)

    assert result["context_id"].to_list() == [
        "CTX_0001",
        "CTX_0001",
        "CTX_0002",
        "CTX_0002",
    ]


def test_original_messages_are_preserved():
    df = create_test_data()

    result = assign_context_ids(df, gap_minutes=30)

    assert result["message"].to_list() == df["message"].to_list()
    assert result["message_id"].to_list() == df["message_id"].to_list()


def test_missing_timestamp_raises_error():
    df = create_test_data().with_columns(
        pl.when(pl.col("message_id") == 2)
        .then(None)
        .otherwise(pl.col("timestamp"))
        .alias("timestamp")
    )

    with pytest.raises(ValueError):
        assign_context_ids(df)


def test_negative_gap_raises_error():
    df = create_test_data()

    with pytest.raises(ValueError):
        assign_context_ids(df, gap_minutes=-5)
