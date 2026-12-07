
from datetime import datetime

import polars as pl
import pytest

from src.retrieval.dataset_builder import (
    build_retrieval_dataset,
)


def create_test_data():
    return pl.DataFrame({
        "message_id": [1, 2, 3, 4],
        "timestamp": [
            datetime(2026, 4, 27, 10, 0),
            datetime(2026, 4, 27, 10, 5),
            datetime(2026, 4, 27, 10, 10),
            datetime(2026, 4, 27, 10, 15),
        ],
        "sender": ["Amina", "Daniel", None, "Chika"],
        "message": [
            "Where is the dataset?",
            "<Media omitted>",
            "Group created by Amina",
            "It is in the shared folder.",
        ],
        "context_id": [
            "CTX_0001",
            "CTX_0001",
            "CTX_0001",
            "CTX_0001",
        ],
        "source_line": [1, 2, 3, 4],
        "is_edited": [False, False, False, False],
        "parse_status": [
            "success",
            "success",
            "sender_unresolved",
            "success",
        ],
        "message_type": [
            "text",
            "media_placeholder",
            "system_information",
            "text",
        ],
    })


def test_only_text_messages_are_selected():
    result = build_retrieval_dataset(create_test_data())

    assert result.height == 2
    assert result["message_id"].to_list() == [1, 4]


def test_unresolved_sender_text_is_not_excluded():
    df = create_test_data().with_columns(
        pl.when(pl.col("message_id") == 1)
        .then(None)
        .otherwise(pl.col("sender"))
        .alias("sender"),
        pl.when(pl.col("message_id") == 1)
        .then(pl.lit("sender_unresolved"))
        .otherwise(pl.col("parse_status"))
        .alias("parse_status"),
    )

    result = build_retrieval_dataset(df)

    assert 1 in result["message_id"].to_list()


def test_empty_messages_are_excluded():
    df = create_test_data().with_columns(
        pl.when(pl.col("message_id") == 1)
        .then(pl.lit("   "))
        .otherwise(pl.col("message"))
        .alias("message")
    )

    result = build_retrieval_dataset(df)

    assert 1 not in result["message_id"].to_list()


def test_original_dataframe_is_not_modified():
    df = create_test_data()
    original_height = df.height

    build_retrieval_dataset(df)

    assert df.height == original_height


def test_missing_required_column_raises_error():
    df = create_test_data().drop("context_id")

    with pytest.raises(ValueError):
        build_retrieval_dataset(df)
