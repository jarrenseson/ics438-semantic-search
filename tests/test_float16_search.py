"""Test notebook scoring with float16 storage and float32 calculations."""
import ast
import json
from pathlib import Path
from time import perf_counter
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = json.loads((ROOT / 'notebooks/liveQuery.ipynb').read_text(encoding='utf-8'))


class SearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(438)
        self.matrix = rng.normal(size=(23, 768)).astype(np.float16)
        self.ns = dict(np=np, pd=pd, perf_counter=perf_counter, TITLE_WEIGHT=1.,
                       title_embeddings=self.matrix, body_embeddings=None, body_inverse=None)
        precise = self.matrix.astype(np.float32)
        self.inverse = 1 / np.linalg.norm(precise, axis=1)
        query = rng.normal(size=768).astype(np.float32)
        self.query = query / np.linalg.norm(query)
        self.ns.update(title_inverse=self.inverse,
                       model=type('Encoder', (), {'encode': lambda _, *a, **kw: self.query})(),
                       questions=pd.DataFrame({'Id': range(23), 'Title': [str(i) for i in range(23)]}))
        exec(compile(''.join(NB['cells'][2]['source']), 'search cell', 'exec'), self.ns)

    def test_block_scores_match_float32_reference(self):
        expected = (self.matrix.astype(np.float32) @ self.query) * self.inverse
        actual = self.ns['embedding_scores'](self.matrix, self.inverse, self.query, block_size=4)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_title_only_does_not_require_body_file(self):
        def missing(filename):
            raise FileNotFoundError(filename)
        self.ns['open_embeddings'] = missing
        hits, _ = self.ns['search_questions']('Python list')
        self.assertEqual(len(hits), 10)
        self.assertTrue(hits.similarity.is_monotonic_decreasing)
        with self.assertRaisesRegex(FileNotFoundError, 'post_embeddings.float16.npy'):
            self.ns['search_questions']('Python list', title_weight=.8)

    def test_body_is_loaded_once_and_weights_are_correct(self):
        calls = []
        def load(filename):
            calls.append(filename)
            return -self.matrix, self.inverse
        self.ns['open_embeddings'] = load
        for weight in (0., .8):
            hits, _ = self.ns['search_questions']('Python list', title_weight=weight)
            reference = (2 * weight - 1) * (
                (self.matrix.astype(np.float32) @ self.query) * self.inverse)
            rows = np.argsort(-reference, kind='stable')[:10]
            self.assertEqual(hits.question_id.tolist(), rows.tolist())
            np.testing.assert_allclose(hits.similarity, reference[rows], atol=1e-6)
        self.assertEqual(calls, ['post_embeddings.float16.npy'])


if __name__ == '__main__':
    unittest.main()
