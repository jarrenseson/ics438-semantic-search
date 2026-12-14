"""Storage validation, ranking parity and evaluation output contracts."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from stackoverflow_search.embeddings import EmbeddingStore
from stackoverflow_search.evaluation import run_evaluation, token_f1, rouge_l_f1
from stackoverflow_search.ranking import top_indices


class ComponentsTests(unittest.TestCase):
    def test_ranking_matches_on_cutoff_ties(self):
        rng = np.random.default_rng(438)
        for count in (1, 10, 1000):
            for scores in (np.zeros(count), rng.integers(-3, 4, count).astype(float)):
                for k in {1, min(count, 10), count}:
                    np.testing.assert_array_equal(top_indices(scores, k, 'full'),
                                                  top_indices(scores, k, 'partial'))

    def test_float16_storage_cache_and_validation(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            values = np.array([[1, 2, 3], [3, 1, 4]], dtype=np.float16)
            path = folder / 'title_embeddings.float16.npy'
            np.save(path, values)
            store = EmbeddingStore(folder, folder / 'cache', 2, dimensions=3)
            try:
                matrix, inverse = store.get('title')
                self.assertIs(store.get('title')[0], matrix)
                np.testing.assert_allclose(inverse, 1 / np.linalg.norm(values.astype(np.float32), axis=1))
                self.assertNotIn('body', store._loaded)
                with self.assertRaises(FileNotFoundError):
                    store.get('body')
            finally:
                store.close()
            np.save(path, values.astype(np.float32))
            with self.assertRaises(ValueError):
                store.get('title')
            np.save(path, np.zeros_like(values))
            with self.assertRaises(ValueError):
                store.get('title')

    def test_evaluation_metrics_and_explicit_csv_output(self):
        self.assertEqual(token_f1('python list', 'list python'), 1)
        self.assertEqual(rouge_l_f1('python list', 'list python'), .5)
        quality = pd.DataFrame({'query': ['python list'], 'title': ['list python'],
                                'configuration': ['Title only']})
        times = pd.DataFrame({'search_ms': [1.]})
        summary = pd.DataFrame({'mean_token_f1_at_10': [1.], 'mean_bertscore_f1_at_10': [.9],
                                'median_end_to_end_ms': [1.], 'mean_end_to_end_ms': [1.]},
                               index=pd.Index(['Title only'], name='configuration'))
        with patch('stackoverflow_search.evaluation.evaluate_retrieval',
                   return_value=(quality, times, summary)), patch(
                'stackoverflow_search.evaluation.benchmark_selection', return_value=(times, times)):
            result = run_evaluation(object(), ['python list'])
            self.assertEqual(result.summary.loc['Title only', 'mean_rouge_l_f1_at_10'], .5)
            with TemporaryDirectory() as directory:
                result.save(directory)
                self.assertEqual(len(list(Path(directory).glob('*.csv'))), 5)


if __name__ == '__main__':
    unittest.main()
