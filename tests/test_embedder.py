
import numpy as np
import pytest

from src.retrieval.embedder import (
    DEFAULT_MODEL,
    generate_embeddings,
    load_embedding_model,
)


class FakeEmbeddingModel:
    """A lightweight model for testing without downloading a real model."""

    def encode(self, texts, **kwargs):
        self.received_texts = texts
        self.received_kwargs = kwargs

        return np.array([
            [0.6, 0.8, 0.0]
            for _ in texts
        ])


def test_generate_embeddings():
    model = FakeEmbeddingModel()

    texts = ["Hello world", "How are you?"]
    embeddings = generate_embeddings(texts, model)

    assert embeddings.shape == (2, 3)
    assert isinstance(embeddings, np.ndarray)


def test_embeddings_are_normalized():
    model = FakeEmbeddingModel()

    embeddings = generate_embeddings(["Hello world"], model)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0)


def test_model_receives_correct_settings():
    model = FakeEmbeddingModel()

    generate_embeddings(["Hello world"], model)

    assert model.received_kwargs["convert_to_numpy"] is True
    assert model.received_kwargs["normalize_embeddings"] is True
    assert model.received_kwargs["show_progress_bar"] is True


def test_empty_text_collection():
    model = FakeEmbeddingModel()

    with pytest.raises(ValueError, match="cannot be empty"):
        generate_embeddings([], model)


def test_empty_document_is_rejected():
    model = FakeEmbeddingModel()

    with pytest.raises(ValueError, match="non-empty text"):
        generate_embeddings(["Hello", "   "], model)


def test_load_embedding_model(monkeypatch):
    import src.retrieval.embedder as embedder

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

    monkeypatch.setattr(
        embedder,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )

    model = load_embedding_model()

    assert model.model_name == DEFAULT_MODEL
