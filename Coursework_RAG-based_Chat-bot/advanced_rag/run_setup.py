"""Recreate CORD-19 CSVs and create or resume an Elasticsearch index."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index",
        metavar="NAME",
        help="Target index; defaults to INDEX from the environment or config.py",
    )
    args = parser.parse_args()

    from src import config as cfg

    index = cfg.INDEX if args.index is None else args.index.strip()
    if not index:
        parser.error("The target index must be nonempty")

    from src.dataset import (
        clean_csv,
        export_raw_csv,
        iter_documents,
        load_papers,
        prepare_evaluation_csvs,
    )
    from src.indexer import (
        build_manifest,
        create_es_client,
        ensure_index,
        index_missing_chunks,
    )
    from src.retriever import get_embedder

    print("Data directory:", cfg.DATA_DIR, flush=True)
    print("Target Elasticsearch index:", index, flush=True)

    print("Exporting raw dataset...", flush=True)
    print(export_raw_csv(), flush=True)

    print("Cleaning dataset...", flush=True)
    print(clean_csv(), flush=True)

    print("Preparing queries and relevance judgments...", flush=True)
    prepare_evaluation_csvs()

    papers, excluded_ids = load_papers()
    print("Loading embedding model...", flush=True)
    embedder = get_embedder()
    max_tokens = int(embedder.max_seq_length)
    manifest = build_manifest(papers, excluded_ids, max_tokens)

    es = create_es_client()
    try:
        print("Validating or creating index...", flush=True)
        ensure_index(es, index, manifest)

        print("Indexing documents...", flush=True)
        print(index_missing_chunks(
            es,
            index,
            iter_documents(papers, embedder.tokenizer, max_tokens),
            embedder,
        ), flush=True)
    finally:
        es.close()

    print("Dataset preparation and indexing completed.", flush=True)
    print("Use the same INDEX for evaluation and app startup:", index, flush=True)


if __name__ == "__main__":
    main()
