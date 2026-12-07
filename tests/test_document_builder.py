
from datetime import datetime

import polars as pl
import pytest

from src.retrieval.document_builder import (
    build_message_documents,
)


def create_test_data():
    return pl.DataFrame({
        "message_id": [1, 2],
        "timestamp": [
            datetime(2026, 4, 27, 10, 0),
            datetime(2026, 4, 27, 10, 5),
        ],
        "sender": ["Amina", "Daniel"],
        "message": [
            "Where is the dataset?",
            "It is in the shared folder.",
        ],
        "context_id": ["CTX_0001", "CTX_0001"],
        "source_line": [1, 2],
        "is_edited": [False, False],
        "parse_status": ["success", "success"],
    })


def test_each_message_becomes_a_document():
    result = build_message_documents(create_test_data())

    assert result.height == 2
    assert result["document_id"].to_list() == [
        "MESSAGE_1",
        "MESSAGE_2",
    ]


def test_message_content_is_preserved():
    result = build_message_documents(create_test_data())

    assert result["text"].to_list() == [
        "Where is the dataset?",
        "It is in the shared folder.",
    ]


def test_original_message_metadata_is_preserved():
    result = build_message_documents(create_test_data())

    assert result["message_id"].to_list() == [1, 2]
    assert result["context_id"].to_list() == [
        "CTX_0001",
        "CTX_0001",
    ]


def test_unresolved_sender_is_preserved():
    df = create_test_data().with_columns(
        pl.when(pl.col("message_id") == 1)
        .then(pl.lit(None))
        .otherwise(pl.col("sender"))
        .alias("sender"),
        pl.when(pl.col("message_id") == 1)
        .then(pl.lit("sender_unresolved"))
        .otherwise(pl.col("parse_status"))
        .alias("parse_status"),
    )

    result = build_message_documents(df)

    assert result["sender"][0] is None
    assert result["parse_status"][0] == "sender_unresolved"


def test_missing_column_raises_error():
    df = create_test_data().drop("context_id")

    with pytest.raises(ValueError):
        build_message_documents(df)
