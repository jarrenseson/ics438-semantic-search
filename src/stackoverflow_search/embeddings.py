"""Device-aware, bounded-memory generation for the embedding notebooks."""
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


MODELS = {
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": "",
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def available_cpus():
    """Respect process affinity and a Slurm per-task CPU allocation."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    return max(1, min(count, int(allocation))) if allocation else max(1, count)


def execution_plan(*, device="auto", cpu_workers=None):
    import torch

    cpus = available_cpus()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:
            raise ValueError("CUDA was selected, but no CUDA device is available.")
    elif device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS was selected, but it is not available.")
        devices = ["mps"]
    elif device == "cpu":
        # Several model copies, each with native CPU threads, avoid one copy per core.
        workers = cpu_workers if cpu_workers is not None else max(1, cpus // 4)
        if not isinstance(workers, int) or not 1 <= workers <= cpus:
            raise ValueError("CPU workers must be between 1 and the CPU budget.")
        devices = ["cpu"] * workers
    else:
        raise ValueError("Use auto, cpu, cuda, or mps.")
    return {
        "device": device,
        "devices": devices,
        "cpu_budget": cpus,
        "threads_per_worker": max(1, cpus // len(devices)),
        "batch_size": 32 if device == "cpu" else 64,
    }


def generate_embeddings(model_name, csv_path, output_dir, *, plan,
                        batch_size=None, worker_chunk_size=256, rows_per_block=None):
    """Stream raw CSV rows to normalized float32 arrays, then publish a complete folder.

    Existing output folders are protected. A failed run removes only its own
    temporary folder. The two fields use the same pool, so they do not compete
    for the same GPU memory or CPU threads.
    """
    if model_name not in MODELS:
        raise ValueError("Use one of the models configured for these notebooks.")
    batch_size = plan["batch_size"] if batch_size is None else batch_size
    if rows_per_block is None:
        rows_per_block = worker_chunk_size * len(plan["devices"]) * 4
    if min(batch_size, worker_chunk_size, rows_per_block) < 1:
        raise ValueError("Batch, chunk, and block sizes must be positive.")
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new folder for a new run.")

    # Spawned model workers inherit these limits before loading native libraries.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(plan["threads_per_worker"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer
    from tqdm.auto import tqdm

    torch.set_num_threads(plan["threads_per_worker"])
    csv_path = Path(csv_path)
    csv_options = dict(encoding="ISO-8859-1", keep_default_na=False)
    ids = pd.read_csv(csv_path, usecols=["Id"], dtype={"Id": "int64"}, **csv_options)["Id"].to_numpy()
    if not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Question IDs must be nonempty and unique.")
    # Load on CPU before sharing a model with multiple worker processes.
    use_pool = len(plan["devices"]) > 1
    model = SentenceTransformer(model_name, device="cpu" if use_pool else plan["devices"][0])
    get_dimension = getattr(model, "get_embedding_dimension", None)
    dimension = get_dimension() if get_dimension else model.get_sentence_embedding_dimension()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.{uuid4().hex}.partial"
    staging.mkdir()
    pool = None
    arrays = {}
    try:
        if use_pool:
            pool = model.start_multi_process_pool(target_devices=plan["devices"])
        for field in ("title", "body"):
            arrays[field] = np.lib.format.open_memmap(
                staging / f"{field}_embeddings.npy", mode="w+", dtype=np.float32,
                shape=(len(ids), dimension))
        offset = 0
        reader = pd.read_csv(csv_path, usecols=["Id", "Title", "Body"],
                             dtype={"Id": "int64"}, chunksize=rows_per_block, **csv_options)
        with reader, tqdm(total=len(ids), desc=model_name, unit="questions") as progress:
            for chunk in reader:
                stop = offset + len(chunk)
                if not np.array_equal(ids[offset:stop], chunk["Id"].to_numpy()):
                    raise ValueError("Question rows changed while generating embeddings.")
                for field in ("title", "body"):
                    vectors = model.encode(
                        chunk[field.title()].tolist(), batch_size=batch_size,
                        pool=pool, chunk_size=worker_chunk_size,
                        prompt="", normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)
                    vectors = np.asarray(vectors, dtype=np.float32)
                    if (vectors.shape != (len(chunk), dimension)
                            or not np.isfinite(vectors).all()
                            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
                        raise ValueError(f"Invalid {field} embeddings near row {offset}.")
                    arrays[field][offset:stop] = vectors
                offset = stop
                progress.update(len(chunk))
        if offset != len(ids):
            raise ValueError("Question count changed while generating embeddings.")
        for array in arrays.values():
            array.flush()
            array._mmap.close()
        arrays.clear()
        np.save(staging / "question_ids.npy", ids, allow_pickle=False)
        metadata = {
            "model": model_name, "dimensions": dimension, "documents": len(ids),
            "title_input": "Title", "body_input": "Body", "input": "raw CSV text",
            "normalized": True, "dtype": "float32", "document_prefix": "",
            "query_prefix": MODELS[model_name], "max_seq_length": model.max_seq_length,
            "csv_path": str(csv_path.resolve()),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "execution": dict(plan, batch_size=batch_size,
                              worker_chunk_size=worker_chunk_size, rows_per_block=rows_per_block),
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        # Renaming on the same filesystem publishes all four files together.
        staging.rename(output_dir)
        return metadata
    finally:
        for array in arrays.values():
            array._mmap.close()
        try:
            if pool is not None:
                model.stop_multi_process_pool(pool)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
