from dataclasses import dataclass

from sentence_transformers import SentenceTransformer
from torch import Tensor

from semantic_search.extraction.extract import extract

MODEL_NAME = "all-MiniLM-L6-v2"

@dataclass
class Embeddings:
    ids: list[str]
    vectors: Tensor

def encode_corpus(model: SentenceTransformer, corpus: dict[str, str]) -> Embeddings:
    ids = list(corpus)
    vectors = model.encode_document(
        [corpus[i] for i in ids],
        convert_to_tensor=True,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return Embeddings(ids, vectors)

def encode_queries(model: SentenceTransformer, queries: dict[str, str]) -> Embeddings:
    ids = list(queries)
    vectors = model.encode_query(
        [queries[i] for i in ids],
        convert_to_tensor=True,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return Embeddings(ids, vectors)


if __name__ == "__main__":
    data = extract()
    model = SentenceTransformer(MODEL_NAME)
    embeddings = encode_queries(model, data.queries)
    documents = encode_corpus(model, data.corpus)

    print("SHAPE OF QUERIES")
    print("_________________________________________")
    print(embeddings.shape)

    print("SHAPE OF CORPUS")
    print("_________________________________________")
    print(documents.shape)
