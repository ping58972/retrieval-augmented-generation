# Retrieval-Augmented Generation

A local question-answering pipeline for a fictional operations handbook. It compares generation with and without retrieved context and traces which evidence reached the model.

![Project workflow](artifacts/workflow.png)

## How it works

1. Retrieve with BM25 over an inverted index or dense latent semantic search. The dense path applies TF-IDF, truncated SVD, unit normalization, and FAISS inner-product search.
2. Put selected passages and source IDs into a bounded prompt. Compare with a closed-book prompt using the same deterministic CPU generator and pinned FLAN-T5 Small checkpoint. [Model card](https://huggingface.co/google/flan-t5-small)
3. Measure normalized exact match and ROUGE-L F1, which uses longest-common-subsequence overlap. Separately record gold-source hits and whether the generated phrase occurs in any retrieved passage.

## Skills and technologies

| Skill or technology | Application | Evidence |
| --- | --- | --- |
| Retrieval-augmented generation and prompt design | Construct identified context, compare top-k values, and run a closed-book condition | [Prompt and retrieval code](rag.py), [comparison](benchmark.py) |
| BM25, scikit-learn and FAISS | Compare sparse lexical retrieval with TF-IDF, truncated SVD, and dense search | [Retrievers](rag.py) |
| Hugging Face Transformers and PyTorch | Pin the FLAN-T5 Small checkpoint and run local sequence-to-sequence inference | [Generator](generator.py) |
| ROUGE-L, exact match and evidence audit | Record generated text, source retrieval, and answer-span matches | [Handbook and references](handbook.json), [per-question audit](artifacts/results.json) |
| Python CLI and unittest | Run the experiment and verify behavior | [Benchmark](benchmark.py), [tests](test_project.py) |
| Matplotlib, JSON, and FFmpeg | Produce figures, machine-readable evidence, and a silent walkthrough | [Media renderer](media.py), [output](artifacts/results.json), [video](artifacts/demo.mp4) |

## Benchmark results

The evaluation uses 15 original handbook passages and nine questions.

| Variant | Exact match | Mean ROUGE-L F1 | Gold source hit rate | Answer span support |
| --- | ---: | ---: | ---: | ---: |
| Closed book | 0/9 | 0.093 | — | — |
| BM25 top 1 | 9/9 | 1.000 | 9/9 | 9/9 |
| BM25 top 3 | 8/9 | 0.889 | 9/9 | 8/9 |
| Dense top 3 | 8/9 | 0.889 | 9/9 | 8/9 |

Both top-three variants retrieved the correct outgoing courier policy but generated a passage-like ID instead of **4:20 PM**. The results keep retrieval coverage and generation accuracy separate.

![Measured benchmark results](artifacts/results.png)

- [Full benchmark results and case-level evidence](artifacts/results.json)
- [Silent 15-second walkthrough](artifacts/demo.mp4)

## Run locally

The published run used Python 3.12 on an Apple M4 CPU. Example data is included.

The first run downloads the pinned model and tokenizer from Hugging Face. Model weights are approximately 308 MB. Use `--offline` once cached.

```bash
git clone https://github.com/ping58972/retrieval-augmented-generation.git
cd retrieval-augmented-generation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
```

The benchmark writes JSON and PNG figures to `artifacts/`. Add `--video` to the benchmark command to rebuild the silent MP4 with FFmpeg.

Try `python benchmark.py --question "On what shelf are thermal gloves stored?" --retriever bm25`.

## Scope and interpretation

The short synthetic answers appear verbatim in the handbook. Phrase matching measures lexical support and does not establish entailment for unfamiliar or paraphrased answers. The evaluation contains answerable questions. Google FLAN-T5 Small carries its own Apache 2.0 license.

This portfolio adaptation was prepared with AI assistance. Its examples and measurements were produced for this repository.
