
import numpy as np

from src.retrieval.embedder import (
    load_embedding_model,
    generate_embeddings,
)


def main():
    print("Loading embedding model...")

    model = load_embedding_model()

    texts = [
        "Where is the latest dataset stored?",
        "The latest dataset is in the shared project folder under Data/Raw.",
        "What time is our next planning meeting?",
    ]

    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(texts, model)

    print("\nResults")
    print("-" * 40)

    print("Number of texts:", len(texts))
    print("Embedding shape:", embeddings.shape)

    norms = np.linalg.norm(embeddings, axis=1)
    print("Vector norms:", norms)

    similarity_related = np.dot(embeddings[0], embeddings[1])
    similarity_unrelated = np.dot(embeddings[0], embeddings[2])

    print("\nSimilarity comparison")
    print("-" * 40)

    print("Question vs relevant answer:", similarity_related)
    print("Question vs unrelated message:", similarity_unrelated)


if __name__ == "__main__":
    main()
