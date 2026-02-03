import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def clean(text):
    if pd.isna(text):
        return None
    text = str(text)
    text = text.replace("&nbsp;", " ")
    text = text.replace("\xa0", " ")
    text = text.replace("\r\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    while "  " in text:
        text = text.replace("  ", " ")
    text = text.strip()
    return text if text else None


def create_rich_text(row):
    """Create searchable rich text from medicine data."""
    parts = []
    parts.append(f"Medicine: {row['name']}")

    # Collect uses (indications)
    uses = [row[f'use{i}'] for i in range(5) if pd.notna(row.get(f'use{i}'))]
    if uses:
        parts.append(f"Uses: {', '.join(uses)}")

    # Collect side effects (first 10)
    side_effects = [row[f'sideEffect{i}'] for i in range(10) if pd.notna(row.get(f'sideEffect{i}'))]
    if side_effects:
        parts.append(f"Side effects: {', '.join(side_effects)}")

    if pd.notna(row.get('Therapeutic Class')):
        parts.append(f"Class: {row['Therapeutic Class']}")

    return " | ".join(parts)


class MedicineDatasetLoader:
    def __init__(self):
        pass

    def load(self, csv_path):
        logger.info(f"Reading CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        logger.info(f"CSV loaded: {len(df)} rows, columns: {len(df.columns)} columns")

        df = df.dropna(subset=["name"])
        df = df.drop_duplicates(subset=["name"])
        logger.info(f"After NaN/duplicates cleanup: {len(df)} rows")

        logger.info("Cleaning text columns...")
        if "name" in df.columns:
            df["name"] = df["name"].apply(clean)

        logger.info("Creating rich_text column...")
        df["rich_text"] = df.apply(create_rich_text, axis=1)

        logger.info("Dataset ready")
        return df
