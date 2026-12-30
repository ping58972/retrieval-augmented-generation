import unittest

from benchmark import normalize_answer
from rag import DenseRetriever, SparseRetriever, build_prompt, load_fixture


class RagTests(unittest.TestCase):
    def test_sparse_retrieval_and_prompt(self):
        docs = load_fixture()["documents"]
        keys = SparseRetriever(docs).retrieve("cabinet code replacement locker keys", 1)
        self.assertEqual(keys, ["keys"])
        prompt = build_prompt("Which code?", keys, docs)
        self.assertIn("[keys]", prompt)
        self.assertIn("Cedar 47", prompt)
        self.assertNotIn("Cedar 47", build_prompt("Which code?", [], docs))

    def test_dense_handles_unknown_terms(self):
        dense = DenseRetriever(load_fixture()["documents"])
        self.assertEqual(dense.retrieve("xylophonically", 3), [])
        self.assertLessEqual(len(dense.retrieve("courier parcel", 2)), 2)

    def test_answer_normalization(self):
        self.assertEqual(normalize_answer("4:20 PM."), normalize_answer("4 20 pm"))
