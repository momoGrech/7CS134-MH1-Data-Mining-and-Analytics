"""Evaluate existing retrieval resources without invoking Ollama."""

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config as cfg
from src.dataset import file_sha256, load_evaluation_csvs
from src.evaluator import (
    METHODS,
    SUMMARY_COLUMNS,
    SUMMARY_METRIC_COLUMNS,
    evaluate_methods,
    plot_metrics,
    plot_timings,
    timing_summary,
)
from src.retriever import get_es


def format_comparison(summary):
    """Format a copy so console/exports agree while summary stays numeric."""
    formatted = summary.loc[:, SUMMARY_COLUMNS].copy()
    formatted["avg_time_ms"] = formatted["avg_time_ms"].map(
        lambda value: f"{value:.2f}"
    )
    for column in SUMMARY_METRIC_COLUMNS:
        formatted[column] = formatted[column].map(lambda value: f"{value:.4f}")
    return formatted


def print_comparison(summary):
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)
    print(format_comparison(summary).to_string(index=False, max_cols=None, max_rows=None))


def export_comparison(summary, output_dir, stem="retrieval_benchmark"):
    """Write formatted CSV and Markdown without requiring tabulate."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    formatted = format_comparison(summary)
    csv_path = output_dir / f"{stem}.csv"
    markdown_path = output_dir / f"{stem}.md"
    formatted.to_csv(csv_path, index=False)

    def cell(value):
        return str(value).replace("|", "\\|").replace("\r", "").replace("\n", "<br>")

    lines = [
        "| " + " | ".join(map(cell, formatted.columns)) + " |",
        "| " + " | ".join(
            "---:" if column == "avg_time_ms" or column in SUMMARY_METRIC_COLUMNS else "---"
            for column in formatted.columns
        ) + " |",
    ]
    lines.extend(
        "| " + " | ".join(map(cell, row)) + " |"
        for row in formatted.itertuples(index=False, name=None)
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, markdown_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-id", type=int, default=1)
    parser.add_argument("--last-id", type=int, default=35)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=cfg.DATA_DIR / "evaluation",
    )
    args = parser.parse_args()

    if not 1 <= args.first_id <= args.last_id <= 35:
        parser.error(
            "Use 1 <= first-id <= last-id <= 35"
        )

    es = get_es()
    if not es.indices.exists(index=cfg.INDEX):
        raise RuntimeError(
            f"Prepare the Elasticsearch index first: {cfg.INDEX}"
        )

    corpus_hash = file_sha256(cfg.CORPUS_PATH)
    manifest = es.indices.get_mapping(
        index=cfg.INDEX
    )[cfg.INDEX]["mappings"].get("_meta", {})

    if (
        manifest.get("corpus_sha256") != corpus_hash
        or manifest.get("dataset_id") != cfg.DATASET_ID
        or manifest.get("embedding_model") != cfg.EMBEDDING_MODEL
    ):
        raise ValueError(
            "The index manifest does not match the configured corpus "
            "and embedding model"
        )

    queries_df, _, cumulative_df = load_evaluation_csvs()
    qrels = {
        str(query_id): (
            group.set_index("doc_id")["relevance"]
            .astype(int)
            .to_dict()
        )
        for query_id, group in cumulative_df.groupby("query_id")
    }

    per_query, summary = evaluate_methods(
        args.first_id,
        args.last_id,
        METHODS,
        queries_df=queries_df,
        qrels=qrels,
    )
    timings = timing_summary(per_query)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )
    prefix = args.output_dir / (
        f"eval_{stamp}_{uuid.uuid4().hex[:8]}"
    )

    per_query.to_csv(
        f"{prefix}_per_query.csv", index=False
    )
    summary.to_csv(f"{prefix}_summary.csv", index=False)
    timings.to_csv(f"{prefix}_timings.csv")
    csv_path, markdown_path = export_comparison(summary, args.output_dir)

    pd.DataFrame([{
        "index": cfg.INDEX,
        "dataset_id": cfg.DATASET_ID,
        "judgments": "unfiltered cumulative Round 2 qrels",
        "corpus_sha256": corpus_hash,
        "qrels_sha256": file_sha256(
            cfg.CUMULATIVE_QRELS_PATH
        ),
        "first_query_id": args.first_id,
        "last_query_id": args.last_id,
        "methods": json.dumps(METHODS, sort_keys=True),
        "ndcg_gain": "linear relevance grade",
        "binary_relevance": "grade > 0",
        "latency_protocol": (
            "perf_counter around retrieval and reranking, with CUDA synchronization; "
            "model loading and one full warmup per configuration excluded"
        ),
        "reranker_max_tokens": json.dumps({
            "cross-encoder/ms-marco-MiniLM-L6-v2": 512,
            "BAAI/bge-reranker-v2-m3": cfg.RERANKER_MAX_LENGTH,
        }, sort_keys=True),
    }]).to_csv(
        f"{prefix}_metadata.csv", index=False
    )

    import matplotlib.pyplot as plt

    for suffix, figure in (
        ("metrics", plot_metrics(summary)),
        ("timings", plot_timings(per_query)),
    ):
        figure.savefig(
            f"{prefix}_{suffix}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(figure)

    print_comparison(summary)
    print(f"Saved comparison CSV: {csv_path}")
    print(f"Saved comparison Markdown: {markdown_path}")
    print(
        f"Saved evaluation outputs with prefix: {prefix}"
    )


if __name__ == "__main__":
    main()
