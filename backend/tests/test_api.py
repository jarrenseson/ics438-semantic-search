import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stackoverflow_search import api, paths


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        api.engines.clear()
        self.hits = pd.DataFrame({"rank": range(1, 11), "question_id": range(1, 11),
                                  "title": [f"Post {i}" for i in range(10)],
                                  "similarity": [1 - i / 20 for i in range(10)]})

    def tearDown(self):
        api.engines.clear()
        self.client.close()

    def test_input_validation(self):
        for body in ({"question": "   "}, {"question": "x", "model": "unknown"},
                     {"question": "x", "title_weight": 1.1}, {"question": "x" * 2001}):
            self.assertEqual(self.client.post("/api/search", json=body).status_code, 422)

    def test_search_response_and_cache(self):
        engine = Mock()
        engine.search.return_value = self.hits, 12.5
        posts = self.hits.assign(body="<p>Hello <strong>world</strong></p>",
                                 url="https://stackoverflow.com/questions/1")
        with patch.object(api, "questions", return_value=pd.DataFrame()), \
             patch.object(api, "SearchEngine", return_value=engine) as constructor, \
             patch.object(api, "load_posts", return_value=posts), \
             patch.object(api, "perf_counter", side_effect=[100, 100.5, 200, 200.25]):
            for cold, total in ((True, 500), (False, 250)):
                response = self.client.post("/api/search", json={"question": "  python  list ", "model": "numpy-tfidf"})
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["question"], "python list")
                self.assertEqual(len(data["posts"]), 10)
                self.assertNotIn("<", data["posts"][0]["body"])
                self.assertEqual(data["timing"], {"search_ms": 12.5, "total_ms": total, "cold_start": cold})
            constructor.assert_called_once()
            engine.search.assert_called_with("python list", title_weight=1.0, k=10)

    def test_missing_model(self):
        with patch.object(api, "questions", return_value=pd.DataFrame()), \
             patch.object(api, "SearchEngine", side_effect=FileNotFoundError("missing.npy")):
            self.assertEqual(self.client.post("/api/search", json={"question": "python"}).status_code, 503)

    def test_busy_search(self):
        with api.search_lock:
            self.assertEqual(self.client.post("/api/search", json={"question": "python"}).status_code, 429)

    def test_status_does_not_load_models(self):
        with patch.object(api, "questions") as loader:
            data = self.client.get("/api/status").json()
            self.assertEqual(len(data["models"]), 2)
            loader.assert_not_called()

    def test_shared_paths_survive_backend_move(self):
        self.assertEqual(paths.ROOT, Path(__file__).resolve().parents[2])
        self.assertTrue((paths.ROOT / "notebooks").is_dir())


if __name__ == "__main__":
    unittest.main()
