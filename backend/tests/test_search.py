import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stackoverflow_search.tfidf import fit_csv, TfidfIndex, tokenize
from stackoverflow_search.search import SearchEngine, cosine_similarity, top_indices
from stackoverflow_search.evaluation import evaluate_models, token_f1, rouge_l_f1
from stackoverflow_search.posts import load_posts


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use normal folder permissions; Windows sandbox blocks tempfile's private ACLs.
        cls.folder = Path(__file__).resolve().parents[1] / ".test-search"
        if cls.folder.exists():
            raise RuntimeError("Test fixture folder already exists.")
        cls.folder.mkdir()
        cls.questions = pd.DataFrame({"Id": [11, 22, 33, 44],
                                      "Title": ["python python list", "python sort", "list sort", ""],
                                      "Body": ["sort list", "python", "python sort", ""]})
        cls.csv = cls.folder / "Questions.csv"
        cls.questions.to_csv(cls.csv, index=False)
        for field in ("title", "body"):
            fit_csv(cls.csv, cls.folder / "tfidf" / field, field=field.title(), min_df=1, chunksize=2)
        cls.tfidf = SearchEngine("numpy-tfidf", cls.questions, tfidf_folder=cls.folder / "tfidf")
        mpnet = cls.folder / "mpnet"
        mpnet.mkdir()
        dense = np.zeros((4, 768), dtype=np.float32)
        dense[:, :2] = [[1, 0], [1, 1], [0, 1], [-1, 0]]
        for field in ("title", "body"):
            np.save(mpnet / f"{field}_embeddings.npy", dense)
        np.save(mpnet / "question_ids.npy", cls.questions["Id"].to_numpy())
        query = np.zeros(768, dtype=np.float32)
        query[0] = 1
        cls.mpnet = SearchEngine("all-mpnet-base-v2", cls.questions, mpnet_folder=mpnet,
                                cache_folder=cls.folder / "cache", encoder=SimpleNamespace(encode=lambda *a, **kw: query))

    @classmethod
    def tearDownClass(cls):
        # Close mmap handles before Windows removes the fixture arrays.
        for engine in (cls.tfidf, cls.mpnet):
            for matrix, inverse in engine.fields.values():
                if isinstance(matrix, TfidfIndex):
                    for name in ("values", "indices", "indptr", "idf", "question_ids"):
                        getattr(matrix, name)._mmap.close()
                else:
                    matrix._mmap.close()
                    inverse._mmap.close()
            engine.fields.clear()
        for path in sorted(cls.folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        cls.folder.rmdir()

    def test_idf_and_normalized_sublinear_tf(self):
        index, _ = self.tfidf.load_field("title")
        np.testing.assert_allclose(index.idf, np.log(5 / 3) + 1)
        dense = np.zeros(index.shape)
        for row in range(4):
            lo, hi = index.indptr[row:row + 2]
            dense[row, index.indices[lo:hi]] = index.values[lo:hi]
        expected = np.zeros(3)
        expected[index.vocabulary["python"]] = 1 + np.log(2)
        expected[index.vocabulary["list"]] = 1
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(dense[0], expected, rtol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(dense, axis=1), [1, 1, 1, 0], atol=1e-6)
        query = index.encode("python sort")
        np.testing.assert_allclose(cosine_similarity(query, index), dense @ query, atol=1e-6)

    def test_tokenization(self):
        self.assertEqual(tokenize("C++ C# pandas.DataFrame"), ["c++", "c#", "pandas.dataframe"])

    def test_ties_and_selection(self):
        for scores in (np.zeros(5), np.array([1, 0, 1, 1, -1])):
            for k in range(1, 6):
                np.testing.assert_array_equal(top_indices(scores, k, "full"), top_indices(scores, k, "partial"))

    def test_cosine_and_zero_vectors(self):
        self.assertEqual(cosine_similarity([1, 0], [1, 0]), 1)
        self.assertAlmostEqual(cosine_similarity([1, 1], np.array([1, 0])), 1 / np.sqrt(2), places=6)
        self.assertEqual(cosine_similarity([0, 0], np.array([1, 0])), 0)
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], np.ones(3))

    def test_search_weights_and_ranking(self):
        for engine in (self.tfidf, self.mpnet):
            for weight in (0, 0.8, 1):
                full, _ = engine.search("python list", title_weight=weight, method="full", k=3)
                partial, _ = engine.search("python list", title_weight=weight, method="partial", k=3)
                pd.testing.assert_frame_equal(full, partial)

    def test_out_of_vocabulary(self):
        hits, _ = self.tfidf.search("unseenword", k=3)
        self.assertTrue(hits.empty)
        with self.assertRaises(ValueError):
            self.tfidf.search("unseenword", k=0)

    def test_pruning(self):
        output = self.folder / "pruned"
        metadata = fit_csv(self.csv, output, min_df=2, max_features=1)
        self.assertEqual(metadata["features"], 1)
        # All three terms have equal document frequency; ties use term order.
        import json
        self.assertEqual(json.loads((output / "vocabulary.json").read_text()), {"list": 0})

    def test_row_alignment(self):
        engine = SearchEngine("numpy-tfidf", self.questions.iloc[::-1], tfidf_folder=self.folder / "tfidf")
        with self.assertRaisesRegex(ValueError, "Question rows differ"):
            engine.search("python", k=3)

    def test_evaluation_reports(self):
        reports = evaluate_models([self.tfidf, self.mpnet], ["python list", "sort"], k=3, repetitions=1, include_bertscore=False)
        self.assertEqual(len(reports), 5)
        self.assertEqual(len(reports["quality_and_latency_summary"]), 4)
        self.assertEqual(len(reports["sorting_benchmark"]), 8)
        self.assertIn("mean_token_f1_at_3", reports["quality_and_latency_summary"])
        self.assertTrue(reports["ranked_results_and_quality"]["bertscore_f1"].isna().all())

    def test_metrics(self):
        self.assertEqual(token_f1("python list", "list python"), 1)
        self.assertEqual(rouge_l_f1("python list", "list python"), 0.5)

    def test_posts_preserve_similarity_order(self):
        hits, _ = self.tfidf.search("python list", k=3)
        posts = load_posts(hits, self.csv)
        self.assertEqual(posts["question_id"].tolist(), hits["question_id"].tolist())
        self.assertTrue(posts["similarity"].is_monotonic_decreasing)
        expected = self.questions.set_index("Id")["Body"]
        self.assertEqual(posts["body"].tolist(), expected.loc[posts["question_id"]].tolist())
        self.assertEqual(posts.iloc[0]["url"], f"https://stackoverflow.com/questions/{posts.iloc[0]['question_id']}")


if __name__ == "__main__":
    unittest.main()
