import logging
import sys
import tempfile
from pathlib import Path

import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qdrant_client import models

from encoders.dense import MedicalEmbedder
from loaders.csv_loader import MedicineDatasetLoader
from storage import client, init_collection, COLLECTION_NAME
from qdrant_client.models import PointStruct

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Kpriss2Dev API", description="Hybrid Medicine Search")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global encoder (loaded once)
_dense_encoder = None


def get_encoder():
    global _dense_encoder
    if _dense_encoder is None:
        logger.info("Loading dense encoder...")
        _dense_encoder = MedicalEmbedder("NeuML/pubmedbert-base-embeddings")
    return _dense_encoder


class SearchRequest(BaseModel):
    query: str
    limit: int = 10


@app.get("/")
async def root():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/api/search")
async def search(request: SearchRequest):
    """
    Hybrid search with RRF fusion - single query approach.
    Based on: https://qdrant.tech/articles/hybrid-search/
    """
    logger.info(f"Search query: {request.query}")

    try:
        encoder = get_encoder()

        # Encode query for dense search
        logger.info("Encoding query...")
        query_dense = encoder.model.encode(request.query, normalize_embeddings=True).tolist()

        # Single hybrid query with nested prefetch + RRF fusion
        # Score thresholds filter irrelevant results at the Qdrant level
        logger.info("Performing hybrid search (Dense + Sparse + RRF)...")
        results = client.query_points(
            COLLECTION_NAME,
            prefetch=[
                # Dense vector branch - semantic similarity
                # score_threshold filters low-similarity results
                models.Prefetch(
                    query=query_dense,
                    using="dense",
                    limit=50,
                    score_threshold=0.45,  # Minimum cosine similarity (higher = stricter)
                ),
                # Sparse vector branch - BM25 keyword matching
                models.Prefetch(
                    query=models.Document(
                        text=request.query,
                        model="Qdrant/bm25",
                    ),
                    using="sparse",
                    limit=50,
                    score_threshold=1.0,  # Minimum BM25 score
                ),
            ],
            # RRF fusion combines both branches
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=request.limit,
            with_payload=True,
        )

        logger.info(f"Found {len(results.points)} results")

        # Minimum RRF score (low ranks filtered)
        MIN_RRF_SCORE = 0.10
        final_results = [
            {
                "score": hit.score,
                "name": hit.payload.get("name"),
                "uses": hit.payload.get("uses"),
                "side_effects": hit.payload.get("side_effects"),
                "substitutes": hit.payload.get("substitutes"),
                "therapeutic_class": hit.payload.get("therapeutic_class"),
            }
            for hit in results.points
            if hit.score >= MIN_RRF_SCORE
        ]

        logger.info(f"After score filter: {len(final_results)} results")

        logger.info(f"Returning {len(final_results)} results (filtered)")

        return {"results": final_results}

    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def collect_field(row, prefix, count):
    """Collect multiple columns into a comma-separated string."""
    values = [row[f'{prefix}{i}'] for i in range(count) if pd.notna(row.get(f'{prefix}{i}'))]
    return ", ".join(values) if values else ""


@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...)):
    """Ingest CSV data into Qdrant."""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    logger.info(f"Ingesting file: {file.filename}")

    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Initialize collection
        logger.info("Initializing collection...")
        init_collection()

        # Load and process data
        logger.info("Loading CSV...")
        df = MedicineDatasetLoader().load(tmp_path)
        logger.info(f"Loaded {len(df)} rows")

        # Generate embeddings
        encoder = get_encoder()
        logger.info("Generating dense embeddings...")
        dense_vectors = encoder.encode(df)

        texts = df["rich_text"].tolist()

        # Build points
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

        # Insert in batches
        logger.info(f"Inserting {len(points)} points...")
        batch_size = 500
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(collection_name=COLLECTION_NAME, points=batch)
            logger.info(f"Batch {i // batch_size + 1} inserted")

        # Cleanup
        Path(tmp_path).unlink()

        logger.info("Ingestion complete")
        return {"status": "success", "records": len(points)}

    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
