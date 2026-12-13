"""Check device selection and bounded file output from the notebook itself."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'notebooks/vectorizer.ipynb').read_text(encoding='utf-8'))


def function_from_cell(index, name, namespace):
    tree = ast.parse(''.join(NOTEBOOK['cells'][index]['source']))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    exec(compile(tree, 'vectorizer.ipynb', 'exec'), namespace)
    return namespace[name]


def fake_torch(cuda=0, xpu=0, mps=False):
    def accelerator(count):
        return SimpleNamespace(is_available=lambda: bool(count), device_count=lambda: count)
    return SimpleNamespace(cuda=accelerator(cuda), xpu=accelerator(xpu),
                           backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))


class DeviceTests(unittest.TestCase):
    def plan(self, budget, **hardware):
        return function_from_cell(1, 'select_embedding_devices', {'torch': fake_torch(**hardware)})(budget)

    def test_cpu_uses_more_than_old_cap(self):
        devices, threads = self.plan(64)
        self.assertEqual(devices, ['cpu'] * 8)
        self.assertEqual(len(devices) * threads, 64)
        self.assertEqual(self.plan(1), (['cpu'], 1))

    def test_all_gpus_and_cpu_workers(self):
        devices, threads = self.plan(32, cuda=2)
        self.assertEqual(devices, ['cuda:0', 'cuda:1'] + ['cpu'] * 4)
        self.assertLessEqual(len(devices) * threads, 32)
        self.assertEqual(self.plan(16, xpu=2)[0][:2], ['xpu:0', 'xpu:1'])

    def test_gpu_only_and_metal(self):
        select = function_from_cell(1, 'select_embedding_devices', {'torch': fake_torch(cuda=2)})
        self.assertEqual(select(32, False), (['cuda:0', 'cuda:1'], 16))
        self.assertEqual(self.plan(8, mps=True), (['mps'], 8))


class EncodingTests(unittest.TestCase):
    def test_cpu_pool_matches_single_process_and_publishes_files(self):
        # Use cached weights and a tiny corpus; never touch existing embeddings.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[key] = '1'
        import numpy as np
        import pandas as pd
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(1)
        texts = ['Sort a Python list', 'Undo a Git commit', 'Join SQL tables', 'Read a file']
        model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2', device='cpu')
        expected = model.encode(texts, show_progress_bar=False)
        with TemporaryDirectory(dir=ROOT) as directory:
            ns = dict(np=np, model=model, batch_size=2, worker_chunk_size=1,
                      rows_per_block=2, trange=lambda a, b, c, **kw: range(a, b, c))
            encode = function_from_cell(4, 'encode_column_to_disk', ns)
            pool = model.start_multi_process_pool(target_devices=['cpu', 'cpu'])
            try:
                for name in ('title_embeddings', 'post_embeddings'):
                    path = Path(directory) / f'{name}.partial.npy'
                    encode(pd.Series(texts, name=name), path, pool)
                    final = path.with_name(f'{name}.npy')
                    path.rename(final)
                    actual = np.load(final, allow_pickle=False)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
            finally:
                model.stop_multi_process_pool(pool)


if __name__ == '__main__':
    unittest.main()
