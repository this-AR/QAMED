"""
QAMed — Answer Ratings

Stores user ratings permanently in Qdrant, the one database every deployment has
(Langfuse and Redis are optional, and the HF Space disk is wiped on restart).
"""

import time
import uuid

from qdrant_client.models import PointStruct

from config import RATINGS_COLLECTION


def save_rating(qdrant_client, question: str, answer: str, rating: int, trace_id: str | None = None) -> None:
    """Store one rating. Raises if Qdrant is unavailable, so the UI can say so."""
    if not qdrant_client.collection_exists(RATINGS_COLLECTION):
        qdrant_client.create_collection(RATINGS_COLLECTION, vectors_config={})  # payload only
    qdrant_client.upsert(RATINGS_COLLECTION, points=[PointStruct(
        id=str(uuid.uuid4()),
        vector={},
        payload={"question": question, "answer": answer, "rating": rating,
                 "trace_id": trace_id, "rated_at": time.time()},
    )])
