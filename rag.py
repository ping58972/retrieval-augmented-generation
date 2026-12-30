"""Small-document retrieval, prompt assembly and local sequence generation."""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

STOPWORDS = frozenset("a an are does for how is of on or the to what where which".split())


def tokens(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


def load_fixture():
    return json.loads(Path(__file__).with_name("handbook.json").read_text(encoding="utf-8"))


class SparseRetriever:
    def __init__(self, documents):
        self.postings = defaultdict(list)
        self.lengths = {}
        for key, body in documents.items():
            counts = Counter(tokens(body))
            self.lengths[key] = counts.total()
            for word, frequency in counts.items():
                self.postings[word].append((key, frequency))
        self.average_length = sum(self.lengths.values()) / len(self.lengths) or 1.0

    def retrieve(self, question, k):
        scores = defaultdict(float)
        for term in sorted(set(tokens(question))):
            postings = self.postings.get(term, ())
            idf = math.log1p((len(self.lengths) - len(postings) + 0.5) / (len(postings) + 0.5))
            for key, tf in postings:
                adjustment = 1.2 * (0.25 + 0.75 * self.lengths[key] / self.average_length)
                scores[key] += idf * 2.2 * tf / (tf + adjustment)
        return sorted(scores, key=lambda key: (-scores[key], key))[:k]


class DenseRetriever:
    def __init__(self, documents):
        self.ids = sorted(documents)
        self.tfidf = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2))
        lexical = self.tfidf.fit_transform([documents[key] for key in self.ids])
        dimensions = min(8, lexical.shape[0] - 1, lexical.shape[1] - 1)
        if dimensions < 1:
            raise ValueError("Dense retrieval requires at least two documents and features")
        self.reducer = TruncatedSVD(n_components=dimensions, random_state=11)
        values = self.reducer.fit_transform(lexical)
        embeddings = np.ascontiguousarray(normalize(values), dtype=np.float32)
        faiss.omp_set_num_threads(1)
        self.index = faiss.IndexFlatIP(dimensions)
        self.index.add(embeddings)

    def retrieve(self, question, k):
        lexical = self.tfidf.transform([question])
        if not lexical.nnz:
            return []
        vector = np.ascontiguousarray(normalize(self.reducer.transform(lexical)), dtype=np.float32)
        scores, ids = self.index.search(vector, k)
        return [self.ids[i] for score, i in zip(scores[0], ids[0], strict=True) if i >= 0 and score > 0]


def build_prompt(question, keys, documents):
    context = "\n".join(f"[{key}] {documents[key]}" for key in keys)
    if context:
        return (
            "Read the handbook context and answer the question with a short phrase from it. "
            "If the answer is missing, say unknown.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
    return f"Answer the question in a short phrase.\nQuestion: {question}\nAnswer:"
