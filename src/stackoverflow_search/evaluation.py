"""Retrieval quality, query latency and ranking benchmarks."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd


@dataclass
class EvaluationResults:
    quality: pd.DataFrame
    query_times: pd.DataFrame
    summary: pd.DataFrame
    selection_times: pd.DataFrame
    speedups: pd.DataFrame

    def save(self, directory):
        """Write the five established CSV artifacts only when requested."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.quality.to_csv(directory / 'ranked_results_and_quality.csv', index=False)
        self.query_times.to_csv(directory / 'query_times.csv', index=False)
        self.summary.to_csv(directory / 'quality_and_latency_summary.csv')
        self.selection_times.to_csv(directory / 'sorting_benchmark.csv', index=False)
        self.speedups.to_csv(directory / 'paired_speedups.csv')


def run_evaluation(engine, queries=None, *, repetitions=3, output_dir=None):
    """Measure retrieval and ranking; saving is an explicit caller decision."""
    queries = list(EVALUATION_QUERIES if queries is None else queries)
    if not queries or repetitions < 1 or len(set(queries)) != len(queries):
        raise ValueError('Use nonempty, unique queries and positive repetitions.')
    quality, query_times, summary = evaluate_retrieval(engine, queries)
    quality['rouge_l_f1'] = [rouge_l_f1(q, t) for q, t in zip(quality['query'], quality['title'])]
    summary['mean_rouge_l_f1_at_10'] = quality.groupby('configuration')['rouge_l_f1'].mean()
    summary = summary[['mean_token_f1_at_10', 'mean_rouge_l_f1_at_10',
                       'mean_bertscore_f1_at_10', 'median_end_to_end_ms', 'mean_end_to_end_ms']]
    selection_times, speedups = benchmark_selection(engine, queries, repetitions)
    results = EvaluationResults(quality, query_times, summary, selection_times, speedups)
    if output_dir is not None:
        results.save(output_dir)
    return results

token_pattern = re.compile(r"\w+(?:\.\w+)*(?:\+\+|#)?")
EVALUATION_QUERIES = ['How can I keep only the unique items in a Python list?',
 'How can I undo my last Git commit while keeping my edits?',
 'How do I find values that occur more than once in a SQL table?',
 'How can I order a Python dictionary by its values?',
 'How do I check whether a JavaScript array contains a value?',
 'How can I place a div in the horizontal center of a page?',
 'How do I read a large text file one line at a time in Python?',
 'How can I turn a date string into a Java date object?',
 'How do I combine two pandas tables using a column they share?',
 'How can I change the name of my current local Git branch?']

def token_f1(reference, candidate):
    """Multiset token overlap F1, without stemming."""
    reference_tokens = Counter(token_pattern.findall(reference.casefold()))
    candidate_tokens = Counter(token_pattern.findall(candidate.casefold()))
    overlap = sum((reference_tokens & candidate_tokens).values())
    total = sum(reference_tokens.values()) + sum(candidate_tokens.values())
    return 2 * overlap / total if total else 0.0

def rouge_l_f1(reference, candidate):
    """Calculate ROUGE-L F1 for one query and one returned title."""
    reference_tokens = token_pattern.findall(reference.casefold())
    candidate_tokens = token_pattern.findall(candidate.casefold())
    if not reference_tokens or not candidate_tokens:
        return 0.0
    previous = [0] * (len(candidate_tokens) + 1)
    for reference_token in reference_tokens:
        current = [0]
        for position, candidate_token in enumerate(candidate_tokens, start=1):
            if reference_token == candidate_token:
                length = previous[position - 1] + 1
            else:
                length = max(previous[position], current[position - 1])
            current.append(length)
        previous = current
    matched_tokens = previous[-1]
    return 2 * matched_tokens / (len(reference_tokens) + len(candidate_tokens))

def evaluate_retrieval(engine, queries):
    """Compare title-only and weighted title/body retrieval after warm-up."""
    from bert_score import BERTScorer
    configurations = [('Title only', 1.0), ('80% title + 20% body', 0.8)]
    for _, weight in configurations:
        engine.search('How do I reverse a list?', title_weight=weight)
    result_frames = []
    timing_rows = []
    for index, question in enumerate(queries):
        order = configurations if index % 2 == 0 else configurations[::-1]
        for name, weight in order:
            results, elapsed = engine.search(question, title_weight=weight)
            results['configuration'] = name
            results['query'] = question
            results['token_f1'] = [token_f1(question, title) for title in results['title']]
            result_frames.append(results)
            timing_rows.append((name, question, elapsed))
    results = pd.concat(result_frames, ignore_index=True)
    timings = pd.DataFrame(timing_rows, columns=['configuration', 'query', 'search_ms'])
    pairs = results[['query', 'title']].drop_duplicates().copy()
    scorer = BERTScorer(model_type='roberta-base', num_layers=10, device=str(engine.model.device), batch_size=16)
    _, _, f1 = scorer.score(pairs['title'].tolist(), pairs['query'].tolist())
    pairs['bertscore_f1'] = f1.cpu().numpy()
    results = results.merge(pairs, on=['query', 'title'], validate='many_to_one')
    summary = results.groupby('configuration').agg(
        mean_token_f1_at_10=('token_f1', 'mean'),
        mean_bertscore_f1_at_10=('bertscore_f1', 'mean'),
    ).join(timings.groupby('configuration').agg(
        median_end_to_end_ms=('search_ms', 'median'),
        mean_end_to_end_ms=('search_ms', 'mean'),
    ))
    return (results, timings, summary)

def benchmark_selection(engine, queries, repetitions=3):
    """Pair full and partial ranking timings and assert identical ranked IDs."""
    records = []
    methods = ('full', 'partial')
    for method in methods:
        engine.search('How do I reverse a list?', title_weight=1.0, method=method)
    for repetition in range(repetitions):
        for index, question in enumerate(queries):
            order = methods if (index + repetition) % 2 == 0 else methods[::-1]
            ranked_ids = {}
            for method in order:
                hits, elapsed = engine.search(question, title_weight=1.0, method=method)
                ranked_ids[method] = hits['question_id'].tolist()
                records.append((repetition + 1, question, method, elapsed))
            if ranked_ids['full'] != ranked_ids['partial']:
                raise AssertionError(f'Rankings differ for: {question}')
    timings = pd.DataFrame(records, columns=['repetition', 'query', 'method', 'end_to_end_ms'])
    paired = timings.pivot(index=['repetition', 'query'], columns='method', values='end_to_end_ms')
    paired['speedup'] = paired['full'] / paired['partial']
    return (timings, paired)

