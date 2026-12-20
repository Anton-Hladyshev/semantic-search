from sentence_transformers import SentenceTransformer
from torch import Tensor, topk

from semantic_search.extraction.extract import extract, Dataset
from semantic_search.transforming.transform import (
    MODEL_NAME,
    encode_corpus,
    encode_queries,
)


def cosine_similarity_batch(queries: Tensor, documents: Tensor, eps: float = 1e-8) -> Tensor:
    norm_queries = queries.norm(dim=-1, keepdim=True)
    norm_documents = documents.norm(dim=-1, keepdim=True)

    return (queries @ documents.T) / (norm_queries * norm_documents.T).clamp_min(eps)

def rank(model: SentenceTransformer, raw_data: Dataset, k: int = 10) -> dict[str, list]:
    corpus_embeddings = encode_corpus(model, raw_data.corpus)
    ranks = {}

    for qi in raw_data.queries:
        query_embedding = encode_queries(model, {qi: raw_data.queries[qi]})
        scores = cosine_similarity_batch(query_embedding.vectors, corpus_embeddings.vectors)
        top = topk(scores[0], k)

        results = [(corpus_embeddings.ids[i], s) for s, i in zip(top.values.tolist(), top.indices.tolist())]
        ranks[qi] = results

    return ranks

if __name__ == "__main__":
    raw_data = extract()

    model = SentenceTransformer(MODEL_NAME)

    ranks = rank(model, raw_data)

    print(ranks)
