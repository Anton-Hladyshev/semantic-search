import csv
import json
import os

from dotenv import load_dotenv

load_dotenv()

DATASET_PATH = os.getenv("DATASET_PATH")

SCIFACT = f"{DATASET_PATH}/scifact"


def _read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def extract(path: str = SCIFACT) -> dict:
    try:
        corpus_raw = _read_jsonl(f"{path}/corpus.jsonl")
        corpus = {d["_id"]: d["title"] + " " + d["text"] for d in corpus_raw}
        titles = {d["_id"]: d["title"] for d in corpus_raw}
        queries = {q["_id"]: q["text"] for q in _read_jsonl(f"{path}/queries.jsonl")}

        qrels: dict[str, dict[str, int]] = {}
        with open(f"{path}/qrels/test.tsv") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)
            for qid, did, score in reader:
                qrels.setdefault(qid, {})[did] = int(score)

    except FileNotFoundError as e:
        return {
            "status": "error",
            "data": {"message": f"File not found: {e.filename}"},
        }

    return {
        "status": "success",
        "data": {
            "corpus": corpus,
            "titles": titles,
            "queries": queries,
            "q-relations": qrels,
        },
    }


if __name__ == "__main__":
    result = extract()
    if result["status"] == "success":
        data = result["data"]
        print({k: len(v) for k, v in data.items()})
    else:
        print(result["data"]["message"])
