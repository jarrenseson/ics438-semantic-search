"""Common evaluation metrics and paired ranking benchmarks for both models."""
from collections import Counter
import numpy as np
import pandas as pd
from .tfidf import TOKEN_PATTERN as token_pattern


def evaluate_models(engines, queries, *, k=10, repetitions=3, include_bertscore=True):
    if not queries or repetitions < 1 or not engines:
        raise ValueError("Supply engines, queries, and at least one repetition.")
    configurations = (("Title only", 1.0), ("80% title + 20% body", 0.8))
    # Warm up both fields and ranking methods before measuring searches.
    for engine in engines:
        for _, weight in configurations:
            for method in ("full", "partial"):
                engine.search(queries[0], title_weight=weight, method=method, k=k)
    frames, timings, benchmark, paired = [], [], [], []
    # Alternate model and configuration order to reduce timing bias.
    for index, query in enumerate(queries):
        order = engines if index % 2 == 0 else engines[::-1]
        for engine in order:
            for name, weight in configurations if index % 2 == 0 else configurations[::-1]:
                hits, elapsed = engine.search(query, title_weight=weight, k=k)
                hits["model"], hits["configuration"], hits["query"] = engine.name, name, query
                hits["token_f1"] = [token_f1(query, title) for title in hits["title"]]
                hits["rouge_l_f1"] = [rouge_l_f1(query, title) for title in hits["title"]]
                frames.append(hits)
                timings.append((engine.name, name, query, elapsed, len(hits)))
    results = pd.concat(frames, ignore_index=True)
    if include_bertscore and not results.empty:
        from bert_score import BERTScorer
        pairs = results[["query", "title"]].drop_duplicates().copy()
        scorer = BERTScorer(model_type="roberta-base", num_layers=10, batch_size=16)
        _, _, f1 = scorer.score(pairs["title"].tolist(), pairs["query"].tolist())
        pairs["bertscore_f1"] = f1.cpu().numpy()
        results = results.merge(pairs, on=["query", "title"], validate="many_to_one")
    else:
        results["bertscore_f1"] = np.nan
    timings = pd.DataFrame(timings, columns=["model", "configuration", "query", "search_ms", "returned_count"])
    keys = ["model", "configuration"]
    quality = results.groupby(keys).agg(
        mean_token_f1_at_10=("token_f1", "mean"),
        mean_rouge_l_f1_at_10=("rouge_l_f1", "mean"),
        mean_bertscore_f1_at_10=("bertscore_f1", "mean"))
    summary = timings.groupby(keys).agg(
        median_end_to_end_ms=("search_ms", "median"),
        mean_end_to_end_ms=("search_ms", "mean"),
        mean_returned_count=("returned_count", "mean")).join(quality).reset_index()
    # A query with no known terms is retained in timings with zero returned rows.
    summary["k"] = k
    summary = summary.rename(columns={name: name.replace("_at_10", f"_at_{k}") for name in quality.columns})
    for repetition in range(repetitions):
        for index, query in enumerate(queries):
            order = engines if (index + repetition) % 2 == 0 else engines[::-1]
            for engine in order:
                methods = ("full", "partial") if (index + repetition) % 2 == 0 else ("partial", "full")
                ids, elapsed_by_method = {}, {}
                for method in methods:
                    hits, elapsed = engine.search(query, title_weight=1.0, method=method, k=k)
                    ids[method] = hits["question_id"].tolist()
                    elapsed_by_method[method] = elapsed
                    benchmark.append((engine.name, repetition + 1, query, method, elapsed))
                if ids["full"] != ids["partial"]:
                    raise AssertionError(f"Ranking mismatch: {engine.name}: {query}")
                paired.append((engine.name, repetition + 1, query, elapsed_by_method["full"],
                               elapsed_by_method["partial"], elapsed_by_method["full"] / elapsed_by_method["partial"]))
    return {
        "ranked_results_and_quality": results,
        "query_times": timings,
        "quality_and_latency_summary": summary,
        "sorting_benchmark": pd.DataFrame(benchmark, columns=["model", "repetition", "query", "method", "end_to_end_ms"]),
        "paired_speedups": pd.DataFrame(paired, columns=["model", "repetition", "query", "full", "partial", "speedup"]),
    }

def token_f1(reference, candidate):

    # Convert text to lowercase, tokenize it, and count occurrences
    # of each token in the reference and candidate strings.
    reference_tokens = Counter(
        token_pattern.findall(reference.casefold())
    )

    candidate_tokens = Counter(
        token_pattern.findall(candidate.casefold())
    )

    # Count the tokens shared by both strings.
    # The Counter intersection preserves the minimum shared frequency.
    overlap = sum((reference_tokens & candidate_tokens).values())

    # Calculate the total number of tokens across both strings.
    total = sum(reference_tokens.values()) + sum(candidate_tokens.values())

    # Calculate the harmonic mean of token precision and recall.
    # Return zero when both strings contain no tokens.
    return 2 * overlap / total if total else 0.0

def rouge_l_f1(reference, candidate):
    """Calculate ROUGE-L F1 for one query and one returned title."""

    # Convert both strings to lowercase and extract their tokens.
    reference_tokens = token_pattern.findall(reference.casefold())
    candidate_tokens = token_pattern.findall(candidate.casefold())

    # Return zero if either string contains no tokens.
    if not reference_tokens or not candidate_tokens:
        return 0.0

    # Initialize the dynamic programming row used to calculate
    # the longest common subsequence (LCS).
    #
    # Only the previous and current rows are stored to reduce
    # memory usage compared with a complete LCS matrix.
    previous = [0] * (len(candidate_tokens) + 1)

    # Iterate through every token in the reference query.
    for reference_token in reference_tokens:

        # Initialize the current dynamic programming row.
        current = [0]

        # Compare the reference token with every candidate token.
        for position, candidate_token in enumerate(
            candidate_tokens,
            start=1
        ):

            # Extend the common subsequence if the tokens match.
            if reference_token == candidate_token:
                length = previous[position - 1] + 1

            else:

                # Otherwise, preserve the longest subsequence
                # found in the preceding positions.
                length = max(
                    previous[position],
                    current[position - 1]
                )

            # Store the calculated subsequence length.
            current.append(length)

        # Use the completed row during the next iteration.
        previous = current

    # The final value contains the longest common subsequence length.
    matched_tokens = previous[-1]

    # Calculate the ROUGE-L F1 score using the LCS length
    # and the total number of tokens in both strings.
    return 2 * matched_tokens / (
        len(reference_tokens) + len(candidate_tokens)
    )

evaluation_queries = [

    # Python list operations.
    "How can I keep only the unique items in a Python list?",

    # Git version control.
    "How can I undo my last Git commit while keeping my edits?",

    # SQL database operations.
    "How do I find values that occur more than once in a SQL table?",

    # Python dictionary sorting.
    "How can I order a Python dictionary by its values?",

    # JavaScript array operations.
    "How do I check whether a JavaScript array contains a value?",

    # CSS element positioning.
    "How can I place a div in the horizontal center of a page?",

    # Python file processing.
    "How do I read a large text file one line at a time in Python?",

    # Java date conversion.
    "How can I turn a date string into a Java date object?",

    # Pandas DataFrame operations.
    "How do I combine two pandas tables using a column they share?",

    # Git branch management.
    "How can I change the name of my current local Git branch?",
]
