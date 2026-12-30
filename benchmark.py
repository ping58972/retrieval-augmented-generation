"""Compare closed-book, BM25 RAG and dense RAG on a fictional handbook."""
import argparse
import re
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

from rouge_score import rouge_scorer

from media import bar_chart, publish
from generator import MODEL_ID, MODEL_REVISION
from rag import DenseRetriever, SparseRetriever, build_prompt, load_fixture


def normalize_answer(answer):
    return " ".join(re.findall(r"[a-z0-9]+", answer.casefold()))


def generate(prompts, offline):
    # Keep FAISS and PyTorch native runtimes in separate processes.
    command = [sys.executable, str(Path(__file__).with_name("generator.py"))]
    if offline:
        command.append("--offline")
    process = subprocess.run(command, input=json.dumps(prompts), text=True, check=True,
                             stdout=subprocess.PIPE)
    return json.loads(process.stdout)


def evaluate(fixture, sparse, dense, offline):
    documents = fixture["documents"]
    variants = (("Closed book", None, 0), ("BM25 top 1", sparse, 1),
                ("BM25 top 3", sparse, 3), ("Dense top 3", dense, 3))
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    retrieval = []
    for case in fixture["questions"]:
        question = case["question"]
        retrieval.append({label: retriever.retrieve(question, k) if retriever is not None else []
                          for label, retriever, k in variants})
    prompts = [build_prompt(case["question"], keys, documents)
               for case, methods in zip(fixture["questions"], retrieval, strict=True)
               for keys in methods.values()]
    answers = iter(generate(prompts, offline))
    rows = []
    for case, methods in zip(fixture["questions"], retrieval, strict=True):
        gold, source = case["answer"], case["source"]
        measured = {}
        for label, retriever, _ in variants:
            keys = methods[label]
            answer = next(answers)
            normalized = normalize_answer(answer)
            phrase = f" {normalized} "
            evidence = [key for key in keys if normalized and
                        phrase in f" {normalize_answer(documents[key])} "]
            measured[label] = {
                "answer": answer, "retrieved_ids": keys, "answer_span_source_ids": evidence,
                "exact_match": normalized == normalize_answer(gold),
                "rouge_l_f1": scorer.score(gold, answer)["rougeL"].fmeasure,
                "gold_source_hit": source in keys if retriever is not None else None,
            }
        rows.append({**case, "variants": measured})
    means = {}
    for label, retriever, _ in variants:
        results = [row["variants"][label] for row in rows]
        means[label] = {
            "exact_match": mean(row["exact_match"] for row in results),
            "rouge_l_f1": mean(row["rouge_l_f1"] for row in results),
            "gold_source_hit_rate": mean(row["gold_source_hit"] for row in results)
            if retriever is not None else None,
            "answer_span_support_rate": mean(bool(row["answer_span_source_ids"]) for row in results)
            if retriever is not None else None,
        }
    return rows, means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use a cached model snapshot only")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--question", help="Print one answer with the retrieved source IDs")
    parser.add_argument("--retriever", choices=("bm25", "dense"), default="bm25")
    args = parser.parse_args()
    fixture = load_fixture()
    docs = fixture["documents"]
    sparse, dense = SparseRetriever(docs), DenseRetriever(docs)
    if args.question is not None:
        retriever = sparse if args.retriever == "bm25" else dense
        keys = retriever.retrieve(args.question, 3)
        print(generate([build_prompt(args.question, keys, docs)], args.offline)[0])
        print("Retrieved sources:", ", ".join(keys))
        return
    rows, means = evaluate(fixture, sparse, dense, args.offline)
    rouge = {label: values["rouge_l_f1"] for label, values in means.items()}
    publish(
        {"summary": {"documents": len(docs), "questions": len(rows),
                     "model": MODEL_ID, "revision": MODEL_REVISION, "metrics": means},
         "per_question": rows},
        "Retrieval-augmented generation",
        [("Retrieve evidence", "Rank fictional handbook passages with BM25 or a FAISS dense index."),
         ("Build context", "Insert selected passages and source IDs into the model prompt."),
         ("Audit answers", "Measure ROUGE-L, exact match and whether the gold source was retrieved.")],
        "Short-answer generation with and without retrieval",
        lambda ax: bar_chart(ax, rouge, xlabel="Mean ROUGE-L F1", maximum=1),
        "Retrieval and generation can fail independently. Compare the generated answer with the exact-match label and the passages sent to the model.",
        make_video=args.video,
    )


if __name__ == "__main__":
    main()
