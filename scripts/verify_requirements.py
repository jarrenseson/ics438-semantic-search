"""Check the assignment's search requirements against the application modules.

Run from the project root after installing requirements.txt and creating the
embeddings. StackSample version 2 and both model checkpoints must be cached.
The check uses the full corpus and runs BERTScore; it does not regenerate
embeddings or replace the evaluation CSVs. Timing depends on the machine.
"""

import os
import sys
from pathlib import Path

def main():
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '4'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'src'))
    from stackoverflow_search import ProjectPaths, SearchEngine
    from stackoverflow_search.evaluation import (
        EVALUATION_QUERIES, evaluate_retrieval, benchmark_selection, token_f1, rouge_l_f1,
    )
    from stackoverflow_search.ranking import cosine_similarity, top_indices

    with SearchEngine(ProjectPaths(root)) as engine:
        # The full check includes body scoring; verify both converted files exist.
        title_embeddings, _ = engine.store.get('title')
        body_embeddings, _ = engine.store.get('body')
        print('PASS: model and full corpus load', flush=True)

        cosine, top = cosine_similarity, top_indices
        assert np.isclose(cosine([1, 0], [1, 1]), 1/np.sqrt(2))
        assert cosine([1, 0], [0, 1]) == 0
        assert cosine([1, 0], [-1, 0]) == -1
        for left, right in [([0, 0], [1, 1]), ([1], [1, 2]), ([], [])]:
            try:
                cosine(left, right)
            except ValueError:
                pass
            else:
                raise AssertionError('Invalid cosine input accepted')
        rng = np.random.default_rng(438)
        for size in (1, 10, 1000):
            for scores in (np.zeros(size), rng.integers(-3, 4, size).astype(float), rng.normal(size=size)):
                for k in set((1, min(10, size), size)):
                    assert np.array_equal(top(scores, k, 'full'), top(scores, k, 'partial'))
        assert token_f1('python list', 'list python') == 1
        assert token_f1('a a b', 'a b b') == 2/3
        assert rouge_l_f1('python list', 'list python') == .5
        assert rouge_l_f1('python list', 'python list') == 1
        for metric in (token_f1, rouge_l_f1):
            assert metric('', '') == 0
        print('PASS: cosine, tie handling, full/partial ranking and token metrics', flush=True)

        # Confirm sampled stored rows match current MPNet encodings of source text.
        samples = [0, len(engine.questions)//2, len(engine.questions)-1]
        source_rows = []
        offset = 0
        for chunk in pd.read_csv(engine.questions_path, encoding='ISO-8859-1',
                                 usecols=['Id', 'Title', 'Body'], keep_default_na=False, chunksize=100000):
            for row in samples:
                if offset <= row < offset + len(chunk):
                    source_rows.append((row, chunk.iloc[row-offset]))
            offset += len(chunk)
        for field, name in [('Title', 'title_embeddings'), ('Body', 'body_embeddings')]:
            fresh = engine.model.encode([record[field] for _, record in source_rows],
                                        convert_to_numpy=True, show_progress_bar=False)
            for (row, record), vector in zip(source_rows, fresh):
                stored = {'title_embeddings': title_embeddings, 'body_embeddings': body_embeddings}[name][row]
                similarity = cosine(vector, stored)
                assert similarity > .99999, (field, row, similarity)
                assert record['Id'] == engine.questions.iloc[row]['Id']
        print('PASS: sampled source IDs and title/body MPNet row correspondence', flush=True)

        for weight in (0., .8, 1.):
            hits, elapsed = engine.search(EVALUATION_QUERIES[0], title_weight=weight)
            assert len(hits) == 10 and hits.question_id.nunique() == 10
            assert hits.similarity.is_monotonic_decreasing
            assert np.isfinite(hits.similarity).all() and elapsed > 0
            print(f'PASS: live search weight={weight}, {elapsed:.1f} ms, first={hits.iloc[0].title}', flush=True)

        # Run evaluation in memory. Do not replace the user's result CSV files.
        quality, times, summary = evaluate_retrieval(engine, EVALUATION_QUERIES)
        quality['rouge_l_f1'] = [rouge_l_f1(q,t) for q,t in zip(quality['query'],quality['title'])]
        assert len(quality) == 200 and len(times) == 20
        assert np.isfinite(quality[['token_f1','rouge_l_f1','bertscore_f1']]).all().all()
        selection, paired = benchmark_selection(engine, EVALUATION_QUERIES, repetitions=1)
        assert len(selection) == 20
        print('PASS: all 10 evaluation queries, both configurations, BERTScore, and exact ranking benchmark', flush=True)
        print(summary.to_string(), flush=True)
        print('Median paired speedup:', paired.speedup.median(), flush=True)

        # Check the saved CSVs separately for complete and consistent evaluation data.
        saved = pd.read_csv(root/'results/ranked_results_and_quality.csv')
        assert len(saved) == 200
        for (_, _), group in saved.groupby(['configuration','query']):
            assert group['rank'].tolist() == list(range(1,11))
            assert group.question_id.nunique() == 10
        assert np.allclose(saved.token_f1, [token_f1(q,t) for q,t in zip(saved['query'],saved.title)])
        assert np.allclose(saved.rouge_l_f1, [rouge_l_f1(q,t) for q,t in zip(saved['query'],saved.title)])
        print('PASS: saved result coverage, ranks and token metric values', flush=True)



if __name__ == "__main__":
    main()
