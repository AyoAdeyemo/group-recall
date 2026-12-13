from sentence_transformers import SentenceTransformer
import numpy as np


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(
    model_name: str = DEFAULT_MODEL,
) -> SentenceTransformer:
    """Load and return a Sentence Transformer embedding model."""
    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer,
) -> np.ndarray:
    """Convert text documents into numerical embeddings."""

    if not texts:
        raise ValueError("Text collection cannot be empty")

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("All documents must contain non-empty text")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings