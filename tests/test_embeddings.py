import json
import os
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stackoverflow_search.embeddings import (
    MODELS, available_cpus, execution_plan, generate_embeddings,
)


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(__file__).resolve().parents[1] / f".test-embeddings-{uuid4().hex}"
        self.folder.mkdir()
        self.csv = self.folder / "Questions.csv"
        pd.DataFrame({"Id": [30, 10, 20], "Title": ["alpha", "beta", "alpha beta"],
                      "Body": ["beta alpha", "alpha alpha", "beta"]}).to_csv(self.csv, index=False)

    def tearDown(self):
        shutil.rmtree(self.folder)

    def test_device_selection_and_cpu_budget(self):
        with patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "1"}):
            self.assertEqual(available_cpus(), 1)
        with patch("stackoverflow_search.embeddings.available_cpus", return_value=12):
            cpu = execution_plan(device="cpu")
            self.assertEqual(cpu["devices"], ["cpu"] * 3)
            self.assertEqual(cpu["threads_per_worker"], 4)
            with self.assertRaises(ValueError):
                execution_plan(device="cpu", cpu_workers=13)
            with patch("torch.cuda.is_available", return_value=True), \
                    patch("torch.cuda.device_count", return_value=2):
                self.assertEqual(execution_plan()["devices"], ["cuda:0", "cuda:1"])
            with patch("torch.cuda.is_available", return_value=False), \
                    patch("torch.backends.mps.is_available", return_value=True):
                self.assertEqual(execution_plan()["devices"], ["mps"])

    def test_real_cpu_pool_preserves_row_order_and_output(self):
        # Exercise real SentenceTransformer encoding and Windows-safe spawning
        # without downloading model weights or running the full corpus.
        from sentence_transformers import SentenceTransformer, models
        model = SentenceTransformer(modules=[models.BoW(["alpha", "beta"])], device="cpu")
        plan = dict(device="cpu", devices=["cpu", "cpu"], cpu_budget=2,
                    threads_per_worker=1, batch_size=2)
        for model_name in MODELS:
            output = self.folder / model_name.split("/")[-1]
            with patch("sentence_transformers.SentenceTransformer", return_value=model):
                metadata = generate_embeddings(model_name, self.csv, output, plan=plan,
                                               rows_per_block=2, worker_chunk_size=1)
            np.testing.assert_array_equal(np.load(output / "question_ids.npy"), [30, 10, 20])
            for field in ("title", "body"):
                actual = np.load(output / f"{field}_embeddings.npy")
                texts = pd.read_csv(self.csv)[field.title()].tolist()
                expected = model.encode(texts, normalize_embeddings=True)
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(metadata["query_prefix"], MODELS[model_name])
            self.assertEqual(metadata["document_prefix"], "")
            self.assertEqual(json.loads((output / "metadata.json").read_text())["documents"], 3)
            with self.assertRaises(FileExistsError):
                generate_embeddings(model_name, self.csv, output, plan=plan)
        self.assertFalse(list(self.folder.glob(".*.partial")))

    def test_failure_stops_pool_and_does_not_publish_files(self):
        from unittest.mock import MagicMock
        model = MagicMock()
        model.get_embedding_dimension.return_value = 3
        model.get_sentence_embedding_dimension.return_value = 3
        model.encode.side_effect = RuntimeError("encoding failed")
        plan = dict(device="cuda", devices=["cuda:0", "cuda:1"],
                    cpu_budget=2, threads_per_worker=1, batch_size=2)
        output = self.folder / "failed"
        with patch("sentence_transformers.SentenceTransformer", return_value=model):
            with self.assertRaisesRegex(RuntimeError, "encoding failed"):
                generate_embeddings(next(iter(MODELS)), self.csv, output, plan=plan)
        model.start_multi_process_pool.assert_called_once_with(target_devices=plan["devices"])
        model.stop_multi_process_pool.assert_called_once()
        self.assertFalse(output.exists())
        self.assertFalse(list(self.folder.glob(".*.partial")))

    def test_notebooks_run_from_setup_through_saved_file_checks(self):
        from sentence_transformers import SentenceTransformer, models
        model = SentenceTransformer(modules=[models.BoW(["alpha", "beta"])], device="cpu")
        plan = dict(device="cpu", devices=["cpu"], cpu_budget=1,
                    threads_per_worker=1, batch_size=2)
        notebooks = Path(__file__).resolve().parents[1] / "notebooks"
        names = ("multi_qa_minilm_vectorizer", "bge_small_en_v1_5_vectorizer")
        for name in names:
            notebook = json.loads((notebooks / f"{name}.ipynb").read_text(encoding="utf-8"))
            with patch("sentence_transformers.SentenceTransformer", return_value=model), \
                    patch("stackoverflow_search.embeddings.execution_plan", return_value=plan), \
                    patch("stackoverflow_search.paths.questions_path", return_value=self.csv), \
                    patch("stackoverflow_search.paths.EMBEDDINGS", self.folder):
                scope = {}
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        source = "\n".join(line for line in "".join(cell["source"]).splitlines()
                                           if not line.startswith("%pip"))
                        exec(compile(source, name, "exec"), scope)
                self.assertEqual(scope["saved_metadata"]["model"], scope["MODEL"])


if __name__ == "__main__":
    unittest.main()
