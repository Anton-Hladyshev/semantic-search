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

def _calculate_gain(ranked: list[tuple[str, float]], rels: dict[str, int], k: int = 10) -> list[int]:
    return [rels.get(doc_id, 0) for doc_id, _ in ranked[:k]]


def _apply_cumulative_discount(gains: list[int]) -> float:
    return sum(gain / np.log2(position + 1) for position, gain in enumerate(gains, start=1))


def ndcg_at_k(ranked: dict[str, list[tuple[str, float]]], qrels: dict[str, dict[str, int]], k: int = 10) -> float:
    ndcgs = []

    for qid, rels in qrels.items():
        ideal = sorted((s for s in rels.values() if s > 0), reverse=True)[:k]
        idcg = _apply_cumulative_discount(ideal)
        if idcg == 0:
            continue

        gains = _calculate_gain(ranked.get(qid, []), rels, k)
        dcg = _apply_cumulative_discount(gains)

        ndcg = dcg / idcg
        assert 0 <= ndcg <= 1 + 1e-9, f"nDCG is beyond [0, 1] for {qid}: {ndcg}"
        ndcgs.append(ndcg)

    return float(np.mean(ndcgs))

if __name__ == "__main__":
    raw_data = extract()
    model = SentenceTransformer(MODEL_NAME)
    ranked = rank(model, raw_data)

    hrate = hit_rate_at_k(ranked, raw_data.qrels)
    mrr = mrr_at_k(ranked, raw_data.qrels)
    ndcg = ndcg_at_k(ranked, raw_data.qrels)

    print(hrate)
    print(mrr)
    print(ndcg)
