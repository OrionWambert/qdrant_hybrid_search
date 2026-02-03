import logging
import os

from sentence_transformers import SentenceTransformer

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class MedicalEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Loading SentenceTransformer model: {model_name}")
        logger.info("(First download may take a few minutes...)")
        self.model = SentenceTransformer(model_name)
        logger.info("Model loaded successfully")

    def encode(self, df):
        texts = df["rich_text"].tolist()
        logger.info(f"Encoding {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        logger.info("Encoding complete")
        return embeddings
