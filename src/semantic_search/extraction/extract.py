import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
SCIFACT = Path(os.environ["DATASET_PATH"]) / "scifact"


@dataclass
class Dataset:
    corpus: dict[str, str]
    titles: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def extract(path: Path = SCIFACT) -> Dataset:
    docs = _read_jsonl(path / "corpus.jsonl")

    qrels: dict[str, dict[str, int]] = {}
    with open(path / "qrels" / "test.tsv") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)

    return Dataset(
        corpus={d["_id"]: f"{d['title']} {d['text']}" for d in docs},
        titles={d["_id"]: d["title"] for d in docs},
        queries={q["_id"]: q["text"] for q in _read_jsonl(path / "queries.jsonl")},
        qrels=qrels,
    )


if __name__ == "__main__":
    data = extract()
    print({name: len(field) for name, field in vars(data).items()})
