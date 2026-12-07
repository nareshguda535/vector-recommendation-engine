# Vector Recommendation Engine — Embeddings + FAISS

A content-based recommendation engine over a generated product catalog.
Items are embedded into a vector space, a user profile is the centroid of
their liked items' vectors, and recommendations come from nearest-neighbour
search — blended with a tag-overlap hybrid score.

## Engines (best available wins, always reported)

- **Embeddings:** sentence-transformers `all-MiniLM-L6-v2` semantic
  embeddings, falling back to TF-IDF vectors (still a real vector-space
  model) when the model can't be downloaded/installed
- **Search:** FAISS `IndexFlatIP` over L2-normalised vectors (= cosine
  similarity), falling back to an equivalent numpy search

## What it demonstrates

- Turning catalogue text into embeddings and indexing them for ANN search
- User-profile construction from item vectors (centroid profiling)
- Hybrid ranking: 0.8 × vector similarity + 0.2 × tag overlap, with
  already-liked items excluded
- Offline evaluation: precision@5 against held-out liked items per user,
  including a mixed-taste user whose profile spans two categories

## Tech stack

Python · sentence-transformers · FAISS · scikit-learn · numpy

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the demo

```bash
python demo.py
```

The demo prints the active embedding/search engines, each user's top-5
recommendations, per-user precision@5 and the mean precision@5.

## Project structure

```
catalog.py       generated catalog (50 items, 5 categories) + users with
                 profile / held-out likes
recommender.py   embedding engines, FAISS/numpy search, hybrid ranking
demo.py          end-to-end run with precision@k evaluation
```

## Skills demonstrated

Vector embeddings · semantic similarity · FAISS indexing · recommender
systems · hybrid ranking · offline recommendation evaluation (precision@k)
