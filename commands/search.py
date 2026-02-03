import logging

from qdrant_client import models

from encoders.dense import MedicalEmbedder
from storage import client, COLLECTION_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global encoder (loaded once)
_dense_encoder = None


def _get_encoder():
    """Lazy load dense encoder."""
    global _dense_encoder
    if _dense_encoder is None:
        logger.info("Loading dense encoder...")
        _dense_encoder = MedicalEmbedder("NeuML/pubmedbert-base-embeddings")
    return _dense_encoder


def run(query: str, limit: int = 10):
    """Perform hybrid search with RRF fusion."""
    logger.info(f"Search query: {query}")

    dense_encoder = _get_encoder()

    logger.info("Encoding query (dense + sparse)...")
    query_dense = dense_encoder.model.encode(query, normalize_embeddings=True).tolist()

    logger.info("Hybrid search (RRF fusion)...")
    results = client.query_points(
        COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=query_dense, using="dense", limit=50),
            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="Qdrant/bm25",
                ),
                using="sparse",
                limit=50
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
    )

    logger.info(f"Search complete: {len(results.points)} results found")
    for hit in results.points:
        print(f"\n{'='*50}")
        print(f"Score: {hit.score:.3f}")
        print(f"Name: {hit.payload.get('name', 'N/A')}")
        print(f"Uses: {hit.payload.get('uses', 'N/A')}")
        print(f"Class: {hit.payload.get('therapeutic_class', 'N/A')}")
        side_effects = hit.payload.get('side_effects', '')
        if side_effects:
            print(f"Side Effects: {side_effects[:100]}...")
        substitutes = hit.payload.get('substitutes', '')
        if substitutes:
            print(f"Alternatives: {substitutes}")
