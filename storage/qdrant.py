from qdrant_client import QdrantClient, models

COLLECTION_NAME = "medical_records"
DENSE_VECTOR_SIZE = 768

client = QdrantClient(host="localhost", port=6333)


def init_collection():
    """Initialize the collection with dense and sparse vectors config."""
    client.create_collection(
        COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF  # BM25 IDF weighting
            )
        }
    )
