
from datetime import datetime

import polars as pl
import pytest

from src.retrieval.context_document_builder import (
    build_context_documents,
)


def create_test_data():
    return pl.DataFrame({
        "document_id": [
            "MESSAGE_1",
            "MESSAGE_2",
            "MESSAGE_3",
        ],
        "text": [
            "Where is the dataset?",
            "It is in the shared folder.",
            "Thank you.",
        ],
        "message_id": [1, 2, 3],
        "timestamp": [
            datetime(2026, 4, 27, 10, 0),
            datetime(2026, 4, 27, 10, 5),
            datetime(2026, 4, 27, 11, 0),
        ],
        "sender": ["Amina", "Daniel", "Chika"],
        "context_id": [
            "CTX_0001",
            "CTX_0001",
            "CTX_0002",
        ],
    })


def test_messages_are_grouped_by_context():
    result = build_context_documents(create_test_data())

    assert result.height == 2


def test_context_document_ids_are_created():
    result = build_context_documents(create_test_data())

    assert result["document_id"].to_list() == [
        "CONTEXT_CTX_0001",
        "CONTEXT_CTX_0002",
    ]


def test_messages_are_combined_in_chronological_order():
    result = build_context_documents(create_test_data())

    context_text = result.filter(
        pl.col("context_id") == "CTX_0001"
    )["text"][0]

    assert context_text.index("Where is the dataset?") < (
        context_text.index("It is in the shared folder.")
    )


def test_message_references_are_preserved():
    result = build_context_documents(create_test_data())

    first_context = result.filter(
        pl.col("context_id") == "CTX_0001"
    )

    assert first_context["message_ids"][0].to_list() == [1, 2]
    assert first_context["source_document_ids"][0].to_list() == [
        "MESSAGE_1",
        "MESSAGE_2",
    ]


def test_message_counts_are_correct():
    result = build_context_documents(create_test_data())

    assert result["message_count"].to_list() == [2, 1]


def test_unresolved_sender_is_handled():
    df = create_test_data().with_columns(
        pl.when(pl.col("message_id") == 1)
        .then(pl.lit(None))
        .otherwise(pl.col("sender"))
        .alias("sender")
    )

    result = build_context_documents(df)

    context_text = result.filter(
        pl.col("context_id") == "CTX_0001"
    )["text"][0]

    assert "Unknown sender: Where is the dataset?" in context_text


def test_missing_required_column_raises_error():
    df = create_test_data().drop("context_id")

    with pytest.raises(ValueError):
        build_context_documents(df)
