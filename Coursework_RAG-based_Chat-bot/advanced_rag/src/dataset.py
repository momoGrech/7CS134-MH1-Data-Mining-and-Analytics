"""Prepare and load the CORD-19 CSV corpus and evaluation data."""

import csv
import hashlib
import io
from pathlib import Path

import pandas as pd

from . import config as cfg


_PLACEHOLDERS = {"", "none", "null", "nan", "n/a"}


def export_raw_csv(raw_path=None):
    import ir_datasets

    path = Path(raw_path) if raw_path is not None else cfg.RAW_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = ir_datasets.load(cfg.DATASET_ID)
    fields = ["doc_id", "title", "doi", "date", "abstract"]
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for doc in dataset.docs_iter():
            writer.writerow({field: getattr(doc, field) for field in fields})
            count += 1
    return {"raw_path": str(path), "raw_documents": count}


def clean_csv(raw_path=None, clean_path=None):
    raw_path = Path(raw_path) if raw_path is not None else cfg.RAW_PATH
    clean_path = Path(clean_path) if clean_path is not None else cfg.CORPUS_PATH
    seen_ids, seen_abstracts, valid_docs = set(), set(), []
    counts = {
        "total_raw_docs": 0,
        "invalid_abstract_count": 0,
        "duplicate_id_count": 0,
        "duplicate_abstract_count": 0,
    }
    with raw_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if fields is None or not {"doc_id", "abstract"}.issubset(fields):
            raise ValueError("Raw CSV must contain doc_id and abstract columns.")
        for row in reader:
            counts["total_raw_docs"] += 1
            doc_id = row["doc_id"]
            abstract = row["abstract"].strip()
            if abstract.casefold() in _PLACEHOLDERS:
                counts["invalid_abstract_count"] += 1
                continue
            if doc_id in seen_ids:
                counts["duplicate_id_count"] += 1
                continue
            normalized = " ".join(abstract.lower().split())
            if normalized in seen_abstracts:
                counts["duplicate_abstract_count"] += 1
                continue
            seen_ids.add(doc_id)
            seen_abstracts.add(normalized)
            row["abstract"] = abstract
            valid_docs.append(row)

    valid_docs.sort(key=lambda row: row["doc_id"])
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    with clean_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(valid_docs)
    return {
        **counts,
        "clean_documents": len(valid_docs),
        "clean_path": str(clean_path),
    }


def load_papers(path=None):
    path = Path(path) if path is not None else cfg.CORPUS_PATH
    papers = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"doc_id", "title", "abstract"} - set(papers.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for column in ("doi", "date"):
        if column not in papers:
            papers[column] = ""
    papers = papers[["doc_id", "title", "abstract", "doi", "date"]].copy()
    doc_ids = papers["doc_id"]
    if doc_ids.str.strip().eq("").any() or doc_ids.duplicated().any():
        raise ValueError("Each paper must have a non-empty, unique original doc_id.")

    invalid = papers["abstract"].str.strip().str.casefold().isin(_PLACEHOLDERS)
    excluded_evidence_ids = papers.loc[invalid, "doc_id"].tolist()
    # Preserve the notebook's policy: report these IDs without filtering here.
    return papers, excluded_evidence_ids


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _evaluation_paths(data_dir):
    if data_dir is None:
        return (
            cfg.QUERIES_PATH,
            cfg.RESIDUAL_QRELS_PATH,
            cfg.CUMULATIVE_QRELS_PATH,
        )
    root = Path(data_dir)
    return tuple(root / Path(path).name for path in (
        cfg.QUERIES_PATH, cfg.RESIDUAL_QRELS_PATH, cfg.CUMULATIVE_QRELS_PATH
    ))


def load_evaluation_csvs(data_dir=None):
    """Read existing files only; never download or write during evaluation."""
    paths = _evaluation_paths(data_dir)
    queries, residual, cumulative = (
        pd.read_csv(path, dtype=str, keep_default_na=False) for path in paths
    )
    if len(queries) != 35 or len(residual) != 12_037:
        raise ValueError("Expected 35 round-2 queries and 12,037 residual judgments.")
    residual["relevance"] = residual["relevance"].astype(int)
    cumulative["relevance"] = pd.to_numeric(
        cumulative["relevance"], errors="raise"
    ).astype(int)
    if not set(cumulative["relevance"]).issubset({0, 1, 2}):
        raise ValueError("Cumulative relevance must be 0, 1, or 2.")
    if cumulative.duplicated(["query_id", "doc_id"]).any():
        raise ValueError("Duplicate cumulative query/document judgments.")
    return queries, residual, cumulative


def prepare_evaluation_csvs(data_dir=None):
    """Create missing evaluation CSVs, then load and validate them."""
    queries_path, residual_path, cumulative_path = _evaluation_paths(data_dir)
    for path in (queries_path, residual_path, cumulative_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    if not queries_path.exists() or not residual_path.exists():
        import ir_datasets

        dataset = ir_datasets.load(cfg.DATASET_ID)
        if not queries_path.exists():
            pd.DataFrame([query._asdict() for query in dataset.queries_iter()]).to_csv(
                queries_path, index=False, encoding="utf-8"
            )
        if not residual_path.exists():
            pd.DataFrame([qrel._asdict() for qrel in dataset.qrels_iter()]).to_csv(
                residual_path, index=False, encoding="utf-8"
            )
    if not cumulative_path.exists():
        import requests

        response = requests.get(cfg.CUMULATIVE_QRELS_URL, timeout=60)
        response.raise_for_status()
        pd.read_csv(
            io.StringIO(response.text),
            sep=r"\s+",
            names=["query_id", "iteration", "doc_id", "relevance"],
            dtype=str,
            keep_default_na=False,
        ).to_csv(cumulative_path, index=False, encoding="utf-8")
    return load_evaluation_csvs(data_dir)


def iter_documents(papers_df, tokenizer, embedding_max_tokens,
                   dataset_id=cfg.DATASET_ID):
    """Yield one whole-paper record; IDs remain compatible with the index."""
    for paper in papers_df.itertuples(index=False):
        title, abstract = paper.title.strip(), paper.abstract.strip()
        text = f"Title: {title}\nAbstract: {abstract}"
        input_tokens = len(tokenizer.encode(
            text, add_special_tokens=True, truncation=False, verbose=False
        ))
        yield {
            "chunk_id": f"{paper.doc_id}:abstract:full",
            "chunk_index": 0,
            "doc_id": paper.doc_id,
            "dataset_id": dataset_id,
            "title": title,
            "abstract": abstract,
            "doi": getattr(paper, "doi", "").strip(),
            "date": getattr(paper, "date", "").strip(),
            "section": "Abstract",
            "text": text,
            "embedding_input_tokens": input_tokens,
            "embedding_truncated": input_tokens > embedding_max_tokens,
        }
