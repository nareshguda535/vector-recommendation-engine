"""End-to-end demo: embed the catalog, build user profiles from their liked
items, generate top-5 recommendations, and score precision@5 against each
user's held-out liked items.

    python demo.py
"""
from __future__ import annotations

from catalog import build_catalog, build_users
from recommender import Recommender

K = 5


def main() -> None:
    items = build_catalog()
    users = build_users(items)
    rec = Recommender(items)
    print(f"Catalog: {len(items)} items")
    print(f"Embedding engine: {rec.embedding_engine}")
    print(f"Search engine: {rec.search_engine}\n")

    precisions = []
    for user in users:
        recommendations = rec.recommend(user["profile"], k=K)
        rec_ids = [item["id"] for item, _ in recommendations]
        hits = len(set(rec_ids) & set(user["held_out"]))
        precision = hits / K
        precisions.append(precision)
        names = [item["name"] for item, _ in recommendations]
        print(f"{user['user']}: precision@{K}={precision:.2f}  recs={names}")

    mean_p = sum(precisions) / len(precisions)
    print(f"\nMean precision@{K}: {mean_p:.4f} across {len(users)} users")
    print("Demo complete.")


if __name__ == "__main__":
    main()
