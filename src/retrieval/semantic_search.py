
import numpy as np
import polars as pl


def rank_documents(
    query_embedding: np.ndarray,
    document_embeddings: np.ndarray,
    documents: pl.DataFrame,
    top_k: int = 5,
) -> pl.DataFrame:
    """
    Rank documents by cosine similarity to a query embedding.

    Assumes query and document embeddings are normalized.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    if documents.is_empty():
        raise ValueError("Documents cannot be empty")

    if document_embeddings.ndim != 2:
        raise ValueError("Document embeddings must be a 2D array")

    query_embedding = np.asarray(query_embedding).reshape(-1)

    if document_embeddings.shape[0] != documents.height:
        raise ValueError(
            "Number of embeddings must match number of documents"
        )

    if query_embedding.shape[0] != document_embeddings.shape[1]:
        raise ValueError(
            "Query and document embedding dimensions must match"
        )

    if not np.all(np.isfinite(query_embedding)):
        raise ValueError("Query embedding contains invalid values")

    if not np.all(np.isfinite(document_embeddings)):
        raise ValueError("Document embeddings contain invalid values")

    # Cosine similarity for normalized vectors is their dot product.
    scores = document_embeddings @ query_embedding

    results = (
        documents
        .with_columns(
            pl.Series("similarity_score", scores)
        )
        .sort("similarity_score", descending=True)
        .head(top_k)
    )

    return results
