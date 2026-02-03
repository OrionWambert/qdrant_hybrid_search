# Kpriss2Dev

Hybrid semantic search for medicines using **Qdrant**, **PubMedBERT embeddings**, and **BM25**.

## Features

- **Hybrid Search**: Combines dense (semantic) and sparse (BM25) vectors
- **Medical-Optimized**: Uses PubMedBERT embeddings for biomedical text
- **RRF Fusion**: Reciprocal Rank Fusion for better retrieval
- **Modern Web UI**: Sleek dark-mode interface for searching medicines

## Architecture

```
Query: "headache treatment"
          │
    ┌─────┴─────┐
    ▼           ▼
 Dense       Sparse
(PubMedBERT) (BM25)
    │           │
    └─────┬─────┘
          ▼
    RRF Fusion
          │
          ▼
    Top-K Medicines
```

## Installation

```bash
# Install dependencies
uv sync
# or
pip install -e .

# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant
```

## Usage

### CLI

```bash
# Ingest medicine data
python cli.py ingest --csv data/medicine_dataset.csv

# Search medicines
python cli.py search "headache" --limit 10
python cli.py search "bacterial infection" --limit 5
```

### Web Interface

```bash
# Start the web server
python web/api.py

# Open http://localhost:8000 in your browser
```

## Project Structure

```
kpriss2dev/
├── cli.py                     # CLI entry point
├── commands/
│   ├── ingest.py              # Data ingestion command
│   └── search.py              # Hybrid search command
├── encoders/
│   └── dense.py               # Dense encoder (PubMedBERT)
├── storage/
│   └── qdrant.py              # Qdrant client configuration
├── loaders/
│   └── csv_loader.py          # Medicine data loading & preprocessing
├── web/
│   ├── index.html             # Web interface
│   └── api.py                 # FastAPI backend
├── data/
│   └── medicine_dataset.csv   # Medicine records (not tracked)
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

## Screenshots

![Search for sugar-related medicines](screenshots/search-sugar.png)

![Search for headache treatment](screenshots/search-headache.png)

## Dataset

**Source**: [250k Medicines Usage, Side Effects and Substitutes](https://www.kaggle.com/datasets/shudhanshusingh/250k-medicines-usage-side-effects-and-substitutes) on Kaggle

The medicine dataset contains:
- **name**: Medicine name
- **use0-4**: Indications (what it treats)
- **sideEffect0-41**: Side effects
- **substitute0-4**: Alternative medicines
- **Therapeutic Class**: Drug classification

## How It Works

1. **Load data** from CSV with `MedicineDatasetLoader`
2. **Dense encoding** with PubMedBERT (`NeuML/pubmedbert-base-embeddings`)
3. **Sparse encoding** with Qdrant's built-in BM25 (`Qdrant/bm25`)
4. **Store** both vectors in Qdrant
5. **Hybrid search** with RRF fusion

## Search Examples

| Query | Results |
|-------|---------|
| `headache` | Paracetamol, Aspirin, Ibuprofen... |
| `bacterial infection` | Augmentin, Azithromycin, antibiotics... |
| `allergies` | Allegra, Cetirizine, antihistamines... |
| `sore throat` | Strepsils, anti-inflammatory drugs... |

## Tech Stack

- **Qdrant** - Vector database
- **PubMedBERT** - Medical domain embeddings
- **FastEmbed** - BM25 sparse vectors
- **FastAPI** - Web API
- **Vanilla JS** - Frontend

## License

MIT
