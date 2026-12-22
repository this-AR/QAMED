"""Ratings persist in Qdrant (in-memory client, no server needed)."""
from qdrant_client import QdrantClient

from config import RATINGS_COLLECTION
from services.ratings import save_rating


def test_ratings_accumulate():
    client = QdrantClient(":memory:")
    save_rating(client, "What is the inguinal canal?", "A passage.", 8, "t1")
    save_rating(client, "What is the inguinal canal?", "A passage.", 3)
    payloads = [p.payload for p in client.scroll(RATINGS_COLLECTION)[0]]
    assert sorted(p["rating"] for p in payloads) == [3, 8]
    assert payloads[0]["question"] == "What is the inguinal canal?" and payloads[0]["answer"] == "A passage."
