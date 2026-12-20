import polars as pl
import pytest
from datetime import datetime

from src.retrieval.context_expander import expand_contexts


@pytest.fixture
def sample_documents():
    return pl.DataFrame({
        "document_id": [
            "MESSAGE_1",
            "MESSAGE_2",
            "MESSAGE_3",
            "MESSAGE_4",
        ],
        "text": [
            "Where is the dataset?",
            "It is in Data/Raw.",
            "How should missing dates be handled?",
            "Flag them for review.",
        ],
        "message_id": [1, 2, 3, 4],
        "timestamp": [
            datetime(2026, 4, 27, 17, 40),
            datetime(2026, 4, 27, 17, 43),
            datetime(2026, 4, 27, 18, 0),
            datetime(2026, 4, 27, 18, 5),
        ],
        "sender": [
            "Daniel",
            "Chika",
            "Daniel",
            "Amina",
        ],
        "context_id": [
            "CTX_0001",
            "CTX_0001",
            "CTX_0002",
            "CTX_0002",
        ],
        "is_edited": [False, False, False, False],
    })


def test_expand_selected_context(sample_documents):
    result = expand_contexts(
        sample_documents,
        ["CTX_0001"],
    )

    assert result.height == 2
    assert result["context_id"].unique().to_list() == ["CTX_0001"]


def test_expand_multiple_contexts(sample_documents):
    result = expand_contexts(
        sample_documents,
        ["CTX_0001", "CTX_0002"],
    )

    assert result.height == 4


def test_messages_are_in_chronological_order(sample_documents):
    result = expand_contexts(
        sample_documents,
        ["CTX_0002", "CTX_0001"],
    )

    assert result["message_id"].to_list() == [1, 2, 3, 4]


def test_metadata_is_preserved(sample_documents):
    result = expand_contexts(
        sample_documents,
        ["CTX_0001"],
    )

    assert "sender" in result.columns
    assert "timestamp" in result.columns
    assert "is_edited" in result.columns

    assert result["sender"].to_list() == ["Daniel", "Chika"]


def test_empty_context_list_returns_empty_dataframe(sample_documents):
    result = expand_contexts(sample_documents, [])

    assert result.is_empty()
    assert result.columns == sample_documents.columns


def test_missing_required_column_raises_error(sample_documents):
    incomplete_documents = sample_documents.drop("context_id")

    with pytest.raises(ValueError, match="Missing required columns"):
        expand_contexts(incomplete_documents, ["CTX_0001"])