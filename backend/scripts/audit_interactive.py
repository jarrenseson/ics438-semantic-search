"""Run the actual interactive notebook cells and audit scores on real data."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))
from stackoverflow_search.evaluation import token_f1, rouge_l_f1
from stackoverflow_search.tfidf import vectorize

QUERIES = [
    "How can I keep only the unique items in a Python list?",
    "How do I remove duplicates from a Python list?",
    "How do I combine two pandas tables using a column they share?",
    "How do I merge two pandas DataFrames on a shared column?",
    "How can I undo my last Git commit while keeping my edits?",
    "How can I turn a date string into a Java date object?",
]


def main():
    output = ROOT / "results" / "interactive_audit"
    output.mkdir(parents=True, exist_ok=True)
    notebook = json.loads((ROOT / "notebooks/interactive_search.ipynb").read_text(encoding="utf-8"))
    setup = "\n".join(line for line in "".join(notebook["cells"][1]["source"]).splitlines()
                      if not line.startswith("%pip"))
    frames, times, checks, html = [], [], [], []
    for choice in ("1", "2"):
        scope = {}
        exec(setup, scope)
        with patch("builtins.input", return_value=choice):
            exec("".join(notebook["cells"][2]["source"]), scope)
        for question in QUERIES:
            rendered = []
            scope["display"] = rendered.append
            with patch("builtins.input", return_value=question):
                exec("".join(notebook["cells"][3]["source"]), scope)
            posts = scope["posts"].copy()
            assert len(posts) == len(rendered) == 10
            assert posts["similarity"].is_monotonic_decreasing
            assert posts["body"].notna().all()
            full, _ = scope["engine"].search(question, method="full")
            assert full["question_id"].tolist() == posts["question_id"].tolist()
            engine = scope["engine"]
            matrix, _ = engine.load_field("title")
            rows = engine.questions.index[engine.questions["Id"].isin(posts["question_id"])].to_numpy()
            row_by_id = dict(zip(engine.questions.loc[rows, "Id"], rows))
            rows = [row_by_id[i] for i in posts["question_id"]]
            if choice == "1":
                query = matrix.encode(question).astype(np.float64)
                query /= np.linalg.norm(query)
                independent = []
                for row, title in zip(rows, posts["title"]):
                    lo, hi = matrix.indptr[row:row + 2]
                    indices, values = vectorize(title, matrix.vocabulary, matrix.idf)
                    np.testing.assert_array_equal(indices, matrix.indices[lo:hi])
                    np.testing.assert_allclose(values, matrix.values[lo:hi], atol=1e-6)
                    document = np.zeros(matrix.shape[1], dtype=np.float64)
                    document[indices] = values
                    independent.append(document.dot(query) / np.linalg.norm(document))
            else:
                query = engine.encoder.encode(question, convert_to_numpy=True).astype(np.float64)
                documents = np.asarray(matrix[rows], dtype=np.float64)
                independent = (documents @ query) / (np.linalg.norm(documents, axis=1) * np.linalg.norm(query))
                # Verify the old embedding files against freshly encoded raw titles.
                fresh = engine.encoder.encode(posts["title"].tolist(), convert_to_numpy=True)
                agreement = np.sum(fresh * documents, axis=1) / (np.linalg.norm(fresh, axis=1) * np.linalg.norm(documents, axis=1))
                assert agreement.min() > 0.9999, agreement
            error = float(np.max(np.abs(np.array(independent) - posts["similarity"].to_numpy())))
            assert error < 1e-5, error
            checks.append(dict(model=engine.name, query=question, cosine_max_error=error,
                               full_partial_identical=True, returned=10))
            posts["model"], posts["query"] = engine.name, question
            posts["token_f1"] = [token_f1(question, title) for title in posts["title"]]
            posts["rouge_l_f1"] = [rouge_l_f1(question, title) for title in posts["title"]]
            frames.append(posts)
            times.append(dict(model=engine.name, query=question, search_ms=scope["search_ms"],
                              including_body_load_ms=scope["elapsed_ms"]))
            html.extend(item.data for item in rendered)
            print(engine.name, question, "TOP:", posts.iloc[0]["title"], flush=True)
    results = pd.concat(frames, ignore_index=True)
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="roberta-base", num_layers=10, batch_size=16)
    _, _, f1 = scorer.score(results["title"].tolist(), results["query"].tolist())
    results["bertscore_f1"] = f1.cpu().numpy()
    # Recompute token matching directly from the scorer's model on selected pairs.
    import torch
    manual_checks = []
    for position in (0, 1, 60, 61):
        row = results.iloc[position]
        vectors = []
        for text in (row["title"], row["query"]):
            inputs = scorer._tokenizer(text, return_tensors="pt")
            inputs = {key: value.to(next(scorer._model.parameters()).device) for key, value in inputs.items()}
            with torch.no_grad():
                embedded = scorer._model(**inputs).last_hidden_state[0, 1:-1]
            vectors.append(torch.nn.functional.normalize(embedded, dim=-1))
        similarity = vectors[0] @ vectors[1].T
        precision, recall = similarity.max(dim=1).values.mean(), similarity.max(dim=0).values.mean()
        manual = float((2 * precision * recall / (precision + recall)).cpu())
        difference = float(abs(manual - row["bertscore_f1"]))
        assert difference < 1e-5, difference
        manual_checks.append(dict(title=row["title"], query=row["query"], independent_f1=manual,
                                  reported_f1=float(row["bertscore_f1"]), error=difference))
    results.to_csv(output / "posts_and_scores.csv", index=False)
    pd.DataFrame(times).to_csv(output / "timings.csv", index=False)
    summaries = []
    for k in (1, 10):
        summary = results[results["rank"] <= k].groupby("model")[["token_f1", "rouge_l_f1", "bertscore_f1"]].mean().reset_index()
        summary["k"] = k
        summaries.append(summary)
    pd.concat(summaries).to_csv(output / "summary.csv", index=False)
    (output / "checks.json").write_text(json.dumps(dict(search=checks, bertscore=manual_checks), indent=2), encoding="utf-8")
    (output / "rendered_posts.html").write_text('<!doctype html><meta charset="utf-8">' + "\n".join(html), encoding="utf-8")
    print(pd.concat(summaries).to_string(index=False), flush=True)
    print("All independent checks passed. Saved to", output, flush=True)


if __name__ == "__main__":
    main()
