from sentence_transformers import SentenceTransformer
from torch import Tensor, topk

from semantic_search.extraction.extract import extract
from semantic_search.transforming.transform import (
    MODEL_NAME,
    encode_corpus,
    encode_queries,
)


def cosine_similarity_batch(queries: Tensor, documents: Tensor, eps: float = 1e-8) -> Tensor:
    norm_queries = queries.norm(dim=-1, keepdim=True)
    norm_documents = documents.norm(dim=-1, keepdim=True)

    return (queries @ documents.T) / (norm_queries * norm_documents.T).clamp_min(eps)

if __name__ == "__main__":
    raw_data = extract()

    model = SentenceTransformer(MODEL_NAME)

    corpus_embeddings = encode_corpus(model, raw_data.corpus)
    query_embedding = encode_queries(model, {"30": raw_data.queries["30"]})

    scores = cosine_similarity_batch(query_embedding.vectors, corpus_embeddings.vectors)

    top = topk(scores[0], 10)

    results = [(corpus_embeddings.ids[i], s) for s, i in zip(top.values.tolist(), top.indices.tolist())]

    print(results)
