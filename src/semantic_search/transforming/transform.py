from sentence_transformers import SentenceTransformer
from torch import Tensor

from semantic_search.extraction.extract import extract

MODEL_NAME = "all-MiniLM-L6-v2"


def encode_corpus(model: SentenceTransformer, corpus: dict[str, str]) -> Tensor:
    return model.encode_document(list(corpus.values()), convert_to_tensor=True)


def encode_queries(model: SentenceTransformer, queries: dict[str, str]) -> Tensor:
    return model.encode_query(list(queries.values()), convert_to_tensor=True)


if __name__ == "__main__":
    data = extract()
    model = SentenceTransformer(MODEL_NAME)
    embeddings = encode_queries(model, data.queries)
    print(embeddings.shape)
