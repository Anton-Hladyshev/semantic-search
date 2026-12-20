import numpy as np
from sentence_transformers import SentenceTransformer

from semantic_search.extraction.extract import extract
from semantic_search.searching.search import MODEL_NAME, rank


def hit_rate_at_k(ranked: dict[str, list], qrels: dict[str, dict[str, int]], k: int = 10) -> float:
    hits = [
        any(doc_id in qrels[qid] for doc_id, _ in ranked[qid][:k])
        for qid in qrels
    ]
    return float(np.mean(hits))

def _reciprocal_rank(ranked: list, rels: dict[str, int], k: int = 10) -> float:
    for position, (doc_id, _) in enumerate(ranked[:k], start=1):
        if doc_id in rels:
            return 1 / position
    return 0.0

def mrr_at_k(ranked: dict[str, list], qrels: dict[str, dict[str, int]], k: int = 10) -> float:
    return float(np.mean([_reciprocal_rank(ranked[qid], qrels[qid], k) for qid in qrels]))

if __name__ == "__main__":
    raw_data = extract()
    model = SentenceTransformer(MODEL_NAME)
    ranked = rank(model, raw_data)

    hrate = hit_rate_at_k(ranked, raw_data.qrels)
    mrr = mrr_at_k(ranked, raw_data.qrels)

    print(hrate)
    print(mrr)
