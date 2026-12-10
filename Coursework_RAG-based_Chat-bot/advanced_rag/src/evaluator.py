"""Retrieval evaluation and reusable plots; no service or file I/O on import."""

import math
from time import perf_counter

import pandas as pd

from . import config as cfg

COMMON_SETTINGS = {"limit": 100, "candidate_k": 300}
RERANKER_MODELS = (
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "BAAI/bge-reranker-v2-m3",
)
METHODS = {
    "BM25": {**COMMON_SETTINGS, "mode": "bm25", "rerank": False},
    "Dense": {**COMMON_SETTINGS, "mode": "dense", "rerank": False},
    **{
        f"Dense + reranker ({model})": {
            **COMMON_SETTINGS,
            "method": "Dense + reranker",
            "mode": "dense",
            "rerank": True,
            "reranker_model": model,
        }
        for model in RERANKER_MODELS
    },
    "Hybrid": {**COMMON_SETTINGS, "mode": "hybrid", "rerank": False},
    **{
        f"Hybrid + reranker ({model})": {
            **COMMON_SETTINGS,
            "method": "Hybrid + reranker",
            "mode": "hybrid",
            "rerank": True,
            "reranker_model": model,
        }
        for model in RERANKER_MODELS
    },
}
METHOD_COLUMNS = ["method", "embedding_model", "reranker_model"]
METRIC_COLUMNS = [
    "Precision@5", "Precision@10", "Recall@100", "RR@10", "RR@100", "nDCG@10"
]
SUMMARY_METRIC_COLUMNS = [
    "Precision@5", "Precision@10", "Recall@100", "MRR@10", "MRR@100", "nDCG@10"
]
SUMMARY_COLUMNS = METHOD_COLUMNS + ["avg_time_ms"] + SUMMARY_METRIC_COLUMNS


def retrieval_metrics(hits, judgments, k=10, recall_k=100):
    if any(type(n) is not int or n < 1 for n in (k, recall_k)):
        raise ValueError("Metric cutoffs must be positive integers")
    judgments = {
        str(doc_id).strip(): int(grade)
        for doc_id, grade in judgments.items()
    }
    doc_ids = list(dict.fromkeys(
        str(hit["_source"]["doc_id"]).strip()
        for hit in hits
    ))
    grades = [judgments.get(doc_id, 0) for doc_id in doc_ids]
    top_grades = grades[:k]
    relevant_total = sum(grade > 0 for grade in judgments.values())
    precision = sum(grade > 0 for grade in top_grades) / k
    recall = (
        sum(grade > 0 for grade in grades[:recall_k]) / relevant_total
        if relevant_total else 0.0
    )
    rr_k = next(
        (1 / rank for rank, grade in enumerate(top_grades, start=1) if grade > 0),
        0.0,
    )
    rr_full = next(
        (
            1 / rank
            for rank, grade in enumerate(grades[:recall_k], start=1)
            if grade > 0
        ),
        0.0,
    )

    def dcg(values):
        return sum(
            grade / math.log2(rank + 1)
            for rank, grade in enumerate(values, start=1)
        )

    ideal_dcg = dcg(sorted(judgments.values(), reverse=True)[:k])
    ndcg = dcg(top_grades) / ideal_dcg if ideal_dcg else 0.0
    return {
        "Precision@5": sum(grade > 0 for grade in grades[:5]) / 5,
        f"Precision@{k}": precision,
        f"Recall@{recall_k}": recall,
        f"RR@{k}": rr_k,
        f"RR@{recall_k}": rr_full,
        f"nDCG@{k}": ndcg,
    }


def _load_retrieval_resources(settings):
    """Load models outside measured query calls, without changing shared config."""
    from .retriever import get_embedder, get_es, get_reranker

    resources = {"es": get_es()}
    if settings["mode"] in {"dense", "hybrid"}:
        resources["embedder"] = get_embedder()
    if settings.get("rerank", False):
        resources["reranker_model"] = get_reranker(settings["reranker_model"])
    return resources


def _synchronize_models(resources):
    """Include completed CUDA work in timings; CPU-only use needs no torch import."""
    devices = {
        str(getattr(resources.get(name), "device", "cpu"))
        for name in ("embedder", "reranker_model")
    }
    for device in devices:
        if device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(device=device)


def evaluate_methods(
    first_id,
    last_id,
    methods=None,
    *,
    queries_df,
    qrels,
    retrieve_fn=None,
    resource_loader=None,
    synchronize_fn=None,
):
    """Benchmark warm retrieval, keeping model identities with every measurement.

    ``resource_loader(settings)`` returns kwargs such as ``es``, ``embedder`` and
    a loaded ``reranker_model``. A custom ``retrieve_fn`` does not load live
    resources unless a loader is supplied. ``synchronize_fn(resources)`` can be
    injected for tests or a different accelerator backend. Each configuration
    runs one full, untimed retrieval before any measured queries.
    """
    from .retriever import retrieve

    if retrieve_fn is None:
        retrieve_fn = retrieve
    if retrieve_fn is retrieve and resource_loader is None:
        resource_loader = _load_retrieval_resources
    synchronize_fn = _synchronize_models if synchronize_fn is None else synchronize_fn
    methods = METHODS if methods is None else methods
    topics = queries_df[
        queries_df["query_id"].astype(int).between(first_id, last_id)
    ]
    if topics.empty or not methods:
        raise ValueError("Evaluation requires selected topics and methods")

    topic_records = topics.to_dict("records")
    rows = []
    for configuration, original_settings in methods.items():
        settings = dict(original_settings)
        method_name = settings.pop("method", configuration)
        embedding_name = cfg.EMBEDDING_MODEL if settings["mode"] != "bm25" else "-"
        reranker_name = (
            settings.pop("reranker_model", cfg.RERANKER_MODEL)
            if settings.get("rerank", False) else "-"
        )
        # Model names are metadata until explicitly resolved to model objects.
        settings.pop("reranker_model", None)
        resources = (
            resource_loader({**settings, "reranker_model": reranker_name})
            if resource_loader is not None else {}
        )
        retrieval_kwargs = {**settings, **resources}
        first_topic = topic_records[0]
        warmup_question = first_topic["description"].strip() or first_topic["title"].strip()
        print(f"Warming up {configuration} (excluded from latency)")
        retrieve_fn(
            warmup_question,
            bm25_title=first_topic["title"].strip(),
            **retrieval_kwargs,
        )
        synchronize_fn(resources)

        for topic in topic_records:
            query_id = str(topic["query_id"])
            question = topic["description"].strip() or topic["title"].strip()
            title_kw = topic["title"].strip()
            print(f"{configuration}: question {query_id}")
            synchronize_fn(resources)
            started = perf_counter()
            hits = retrieve_fn(question, bm25_title=title_kw, **retrieval_kwargs)
            synchronize_fn(resources)
            retrieval_seconds = perf_counter() - started
            unique_papers = len({
                str(hit["_source"]["doc_id"]).strip() for hit in hits
            })
            if unique_papers < 50:
                print(f"  Only {unique_papers} unique papers returned.")
            rows.append({
                "method": method_name,
                "embedding_model": embedding_name,
                "reranker_model": reranker_name,
                "query_id": query_id,
                "unique_papers": unique_papers,
                "retrieval_seconds": retrieval_seconds,
                **retrieval_metrics(hits, qrels[query_id], k=10, recall_k=100),
            })

    per_query = pd.DataFrame(rows)
    summary = (
        per_query.groupby(METHOD_COLUMNS, sort=False)[["retrieval_seconds", *METRIC_COLUMNS]]
        .mean()
        .rename(columns={
            "retrieval_seconds": "avg_time_ms",
            "RR@10": "MRR@10",
            "RR@100": "MRR@100",
        })
        .reset_index()
    )
    summary["avg_time_ms"] *= 1000
    summary = summary[SUMMARY_COLUMNS]
    return per_query, summary


def timing_summary(per_query):
    keys = [name for name in METHOD_COLUMNS if name in per_query.columns]
    return per_query.groupby(keys, sort=False)["retrieval_seconds"].agg(
        mean_seconds="mean",
        median_seconds="median",
        p95_seconds=lambda values: values.quantile(0.95),
    )


def plot_metrics(summary):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    values = summary[SUMMARY_METRIC_COLUMNS].copy()
    values.index = _configuration_labels(summary)
    values.plot.bar(ax=ax)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Retrieval metrics")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_timings(per_query):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    timings = timing_summary(per_query).reset_index()
    values = timings[["mean_seconds", "median_seconds", "p95_seconds"]].copy()
    values.index = _configuration_labels(timings)
    values.plot.bar(ax=ax)
    ax.set_ylabel("Seconds per query")
    ax.set_title("Retrieval timings")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def _configuration_labels(frame):
    """Keep the two rerankers distinct on charts without plotting metadata."""
    return [
        (
            f"{row['method']}\n{row['reranker_model'].rsplit('/', 1)[-1]}"
            if row.get("reranker_model", "-") != "-" else row["method"]
        )
        for row in frame.to_dict("records")
    ]
