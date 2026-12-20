
import numpy as np
import polars as pl
import pytest

from src.retrieval.semantic_search import rank_documents


@pytest.fixture
def sample_documents():
    return pl.DataFrame({
        "document_id": ["MESSAGE_1", "MESSAGE_2", "MESSAGE_3"],
        "text": [
            "The dataset is in Data/Raw.",
            "The next meeting is Wednesday.",
            "The dataset has been updated.",
        ],
        "message_id": [1, 2, 3],
        "context_id": ["CTX_0001", "CTX_0002", "CTX_0003"],
    })


@pytest.fixture
def sample_embeddings():
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.8, 0.6, 0.0],
    ])


def test_documents_are_ranked_by_similarity(
    sample_documents, sample_embeddings
):
    query = np.array([1.0, 0.0, 0.0])

    results = rank_documents(
        query,
        sample_embeddings,
        sample_documents,
    )

    assert results["document_id"].to_list() == [
        "MESSAGE_1",
        "MESSAGE_3",
        "MESSAGE_2",
    ]


def test_similarity_scores_are_correct(
    sample_documents, sample_embeddings
):
    query = np.array([1.0, 0.0, 0.0])

    results = rank_documents(
        query,
        sample_embeddings,
        sample_documents,
    )

    scores = results["similarity_score"].to_list()

    assert np.allclose(scores, [1.0, 0.8, 0.0])


def test_top_k_limits_results(
    sample_documents, sample_embeddings
):
    query = np.array([1.0, 0.0, 0.0])

    results = rank_documents(
        query,
        sample_embeddings,
        sample_documents,
        top_k=2,
    )

    assert results.height == 2


def test_metadata_is_preserved(
    sample_documents, sample_embeddings
):
    query = np.array([1.0, 0.0, 0.0])

    results = rank_documents(
        query,
        sample_embeddings,
        sample_documents,
    )

    assert "message_id" in results.columns
    assert "context_id" in results.columns
    assert results["message_id"][0] == 1
    assert results["context_id"][0] == "CTX_0001"


def test_invalid_top_k_raises_error(
    sample_documents, sample_embeddings
):
    with pytest.raises(ValueError, match="top_k"):
        rank_documents(
            np.array([1.0, 0.0, 0.0]),
            sample_embeddings,
            sample_documents,
            top_k=0,
        )


def test_empty_documents_raise_error():
    documents = pl.DataFrame({
        "document_id": [],
        "text": [],
    })

    embeddings = np.empty((0, 3))

    with pytest.raises(ValueError, match="empty"):
        rank_documents(
            np.array([1.0, 0.0, 0.0]),
            embeddings,
            documents,
        )


def test_embedding_count_must_match_documents(
    sample_documents, sample_embeddings
):
    with pytest.raises(ValueError, match="Number of embeddings"):
        rank_documents(
            np.array([1.0, 0.0, 0.0]),
            sample_embeddings[:2],
            sample_documents,
        )


def test_embedding_dimensions_must_match(
    sample_documents, sample_embeddings
):
    with pytest.raises(ValueError, match="dimensions"):
        rank_documents(
            np.array([1.0, 0.0]),
            sample_embeddings,
            sample_documents,
        )


def test_invalid_embedding_values_are_rejected(
    sample_documents, sample_embeddings
):
    invalid_query = np.array([np.nan, 0.0, 0.0])

    with pytest.raises(ValueError, match="invalid values"):
        rank_documents(
            invalid_query,
            sample_embeddings,
            sample_documents,
        )
