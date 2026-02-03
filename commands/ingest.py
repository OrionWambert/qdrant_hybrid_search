import logging
from pathlib import Path

import pandas as pd
from qdrant_client import models
from qdrant_client.models import PointStruct

from encoders.dense import MedicalEmbedder
from loaders.csv_loader import MedicineDatasetLoader
from storage import client, init_collection, COLLECTION_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def collect_field(row, prefix, count):
    """Collect multiple columns into a comma-separated string."""
    values = [row[f'{prefix}{i}'] for i in range(count) if pd.notna(row.get(f'{prefix}{i}'))]
    return ", ".join(values) if values else ""


def run(csv_path: str):
    """Ingest medicine data into Qdrant with dense and sparse embeddings."""
    logger.info("Starting ingestion")

    logger.info("Initializing Qdrant collection...")
    init_collection()

    csv_path = Path(csv_path)
    logger.info(f"Loading CSV: {csv_path}")

    df = MedicineDatasetLoader().load(csv_path)
    logger.info(f"Dataset loaded: {len(df)} rows")

    # Dense embeddings
    logger.info("Initializing dense encoder")
    dense_encoder = MedicalEmbedder("NeuML/pubmedbert-base-embeddings")

    logger.info("Generating dense embeddings...")
    dense_vectors = dense_encoder.encode(df)
    logger.info(f"Dense embeddings generated: shape={dense_vectors.shape}")

    texts = df["rich_text"].tolist()

    # Build points with both dense and sparse vectors
    points = []
    for idx, (_, row) in enumerate(df.iterrows()):
        point = PointStruct(
            id=idx,
            vector={
                "dense": dense_vectors[idx].tolist(),
                "sparse": models.Document(
                    text=texts[idx],
                    model="Qdrant/bm25",
                ),
            },
            payload={
                "name": row["name"],
                "uses": collect_field(row, "use", 5),
                "side_effects": collect_field(row, "sideEffect", 10),
                "substitutes": collect_field(row, "substitute", 5),
                "therapeutic_class": row.get("Therapeutic Class", "") or "",
            }
        )
        points.append(point)

    logger.info(f"Inserting {len(points)} points into Qdrant...")
    batch_size = 500
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )
        logger.info(f"Batch {i // batch_size + 1}/{(len(points) + batch_size - 1) // batch_size} inserted")
    logger.info("Ingestion complete")
