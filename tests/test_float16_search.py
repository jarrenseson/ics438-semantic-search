"""Test application scoring with float16 storage and float32 calculations."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stackoverflow_search import ProjectPaths, SearchEngine
from stackoverflow_search.embeddings import embedding_scores



class SearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(438)
        self.matrix = rng.normal(size=(23, 768)).astype(np.float16)
        precise = self.matrix.astype(np.float32)
        self.inverse = 1 / np.linalg.norm(precise, axis=1)
        query = rng.normal(size=768).astype(np.float32)
        self.query = query / np.linalg.norm(query)
        self.calls = []
        self.body_available = False
        matrix, inverse = self.matrix, self.inverse
        calls = self.calls
        owner = self
        class Store:
            def get(self, field):
                calls.append(field)
                if field == "body" and not owner.body_available:
                    raise FileNotFoundError("post_embeddings.float16.npy")
                return (matrix if field == "title" else -matrix), inverse
            def close(self):
                pass
        self.engine = SearchEngine(
            ProjectPaths(ROOT),
            questions=pd.DataFrame({"Id": range(23), "Title": [str(i) for i in range(23)]}),
            encoder=type('Encoder', (), {'encode': lambda _, *a, **kw: self.query})(),
            store=Store())

    def test_block_scores_match_float32_reference(self):
        expected = (self.matrix.astype(np.float32) @ self.query) * self.inverse
        actual = embedding_scores(self.matrix, self.inverse, self.query, block_size=4)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_title_only_does_not_require_body_file(self):
        hits, _ = self.engine.search('Python list')
        self.assertEqual(len(hits), 10)
        self.assertTrue(hits.similarity.is_monotonic_decreasing)
        self.assertNotIn("body", self.calls)
        with self.assertRaisesRegex(FileNotFoundError, 'post_embeddings.float16.npy'):
            self.engine.search('Python list', title_weight=.8)

    def test_body_weights_are_correct(self):
        self.body_available = True
        for weight in (0., .8):
            hits, _ = self.engine.search('Python list', title_weight=weight)
            reference = (2 * weight - 1) * (
                (self.matrix.astype(np.float32) @ self.query) * self.inverse)
            rows = np.argsort(-reference, kind='stable')[:10]
            self.assertEqual(hits.question_id.tolist(), rows.tolist())
            np.testing.assert_allclose(hits.similarity, reference[rows], atol=1e-6)
        self.assertIn("body", self.calls)

    def test_invalid_queries_and_settings_are_rejected(self):
        for question, options in (
            ('   ', {}), ('Python', {'title_weight': -1}),
            ('Python', {'title_weight': float('nan')}),
            ('Python', {'k': 0}), ('Python', {'k': 24}),
            ('Python', {'method': 'unknown'}),
        ):
            with self.subTest(question=question, options=options):
                with self.assertRaises(ValueError):
                    self.engine.search(question, **options)


if __name__ == '__main__':
    unittest.main()
