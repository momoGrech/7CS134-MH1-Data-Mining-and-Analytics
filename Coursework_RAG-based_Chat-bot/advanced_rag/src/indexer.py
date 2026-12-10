"""Create or safely resume the existing whole-paper Elasticsearch index."""

from itertools import islice
from time import perf_counter

from elasticsearch import Elasticsearch, helpers

from . import config as cfg
from .dataset import file_sha256


def create_es_client(url=None):
    return Elasticsearch(
        url if url is not None else cfg.ES_URL,
        request_timeout=120, retry_on_timeout=True, max_retries=3,
    )


def build_manifest(papers_df, excluded_evidence_ids, embedding_max_tokens,
                   corpus_path=None):
    return {
        "dataset_id": cfg.DATASET_ID,
        "corpus_sha256": file_sha256(
            corpus_path if corpus_path is not None else cfg.CORPUS_PATH
        ),
        "excluded_evidence_ids": list(excluded_evidence_ids),
        "embedding_model": cfg.EMBEDDING_MODEL,
        "normalized_embeddings": True,
        "record_unit": "paper",
        "text_format": "Title: {title}\nAbstract: {abstract}",
        "embedding_max_tokens": int(embedding_max_tokens),
        "embedding_truncation": "right_at_model_limit",
        "eligible_papers": len(papers_df),
    }


def _properties():
    return {
        "chunk_id": {"type": "keyword"},
        "doc_id": {"type": "keyword"},
        "dataset_id": {"type": "keyword"},
        "chunk_index": {"type": "integer"},
        "title": {
            "type": "text", "analyzer": "english", "similarity": "tuned_bm25"
        },
        "abstract": {
            "type": "text", "analyzer": "english", "similarity": "tuned_bm25"
        },
        "doi": {"type": "keyword"},
        "date": {"type": "keyword"},
        "section": {"type": "keyword"},
        "text": {"type": "text"},
        "embedding": {
            "type": "dense_vector", "dims": cfg.VECTOR_DIMS, "index": True,
            "similarity": "cosine", "index_options": {"type": "flat"},
        },
    }


def ensure_index(es, index, manifest):
    if not es.indices.exists(index=index):
        es.indices.create(
            index=index,
            settings={
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "similarity": {
                    "tuned_bm25": {"type": "BM25", "k1": 1.2, "b": 0.4}
                },
            },
            mappings={"_meta": manifest, "properties": _properties()},
        )
        return

    mapping = es.indices.get_mapping(index=index)[index]["mappings"]
    if mapping.get("_meta", {}) != manifest:
        raise ValueError("Index configuration differs: choose a new INDEX name.")
    actual = mapping.get("properties", {})
    expected = _properties()
    for name in ("title", "abstract", "embedding"):
        if any(actual.get(name, {}).get(key) != value
               for key, value in expected[name].items()):
            raise ValueError(f"Existing index has incompatible {name} mapping.")

    settings = es.indices.get_settings(index=index)[index]["settings"]["index"]
    bm25 = settings.get("similarity", {}).get("tuned_bm25", {})
    if (bm25.get("type") != "BM25"
            or float(bm25.get("k1", -1)) != 1.2
            or float(bm25.get("b", -1)) != 0.4):
        raise ValueError("Existing index has incompatible BM25 settings.")

    for name in ("doi", "date"):
        if name in actual and actual[name].get("type") != "keyword":
            raise ValueError(f"Existing {name} field must have keyword mapping.")
    missing = {
        name: expected[name] for name in ("doi", "date") if name not in actual
    }
    if missing:
        es.indices.put_mapping(index=index, properties=missing)


def index_missing_chunks(es, index, chunks, embedder,
                         chunk_batch=200, embedding_batch=32):
    """Resume matching records; backfill metadata without changing vectors."""
    if any(type(value) is not int or value < 1
           for value in (chunk_batch, embedding_batch)):
        raise ValueError("Batch sizes must be positive integers.")

    def sync_gpu():
        if str(embedder.device).startswith("cuda"):
            import torch
            torch.cuda.synchronize(embedder.device)

    iterator = iter(chunks)
    seen = skipped = added = updated_metadata = 0
    totals = {
        "chunking_s": 0.0, "lookup_s": 0.0, "embedding_s": 0.0, "bulk_s": 0.0
    }
    started = perf_counter()
    while True:
        t = perf_counter()
        batch = list(islice(iterator, chunk_batch))
        chunking_s = perf_counter() - t
        if not batch:
            break
        seen += len(batch)

        t = perf_counter()
        documents = es.mget(
            index=index, ids=[chunk["chunk_id"] for chunk in batch],
            source=["text", "doc_id", "doi", "date"], realtime=True,
        )["docs"]
        if len(documents) != len(batch):
            raise RuntimeError("Incomplete multi-get response; stop and inspect.")
        pending, metadata_actions = [], []
        for chunk, existing in zip(batch, documents):
            if "error" in existing:
                raise RuntimeError(f"Chunk lookup failed: {existing}")
            if existing.get("_id") != chunk["chunk_id"]:
                raise RuntimeError("Unexpected document ID in multi-get response.")
            if existing.get("found") is True:
                source = existing.get("_source", {})
                if (source.get("text") != chunk["text"]
                        or source.get("doc_id") != chunk["doc_id"]):
                    raise ValueError(
                        "Stored chunk differs; use the original pipeline or a new index."
                    )
                skipped += 1
                metadata = {name: chunk.get(name, "") for name in ("doi", "date")}
                if any(source.get(name) != value for name, value in metadata.items()):
                    metadata_actions.append({
                        "_op_type": "update", "_index": index,
                        "_id": chunk["chunk_id"], "doc": metadata,
                    })
            elif existing.get("found") is False:
                pending.append(chunk)
            else:
                raise RuntimeError("Missing lookup status; stop and inspect.")
        lookup_s = perf_counter() - t

        embedding_s = bulk_s = 0.0
        actions = list(metadata_actions)
        if pending:
            sync_gpu()
            t = perf_counter()
            vectors = embedder.encode(
                [chunk["text"] for chunk in pending],
                batch_size=embedding_batch, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
            sync_gpu()
            embedding_s = perf_counter() - t
            if len(vectors) != len(pending):
                raise RuntimeError("Embedding count does not match pending chunks.")
            actions.extend(
                {"_index": index, "_id": chunk["chunk_id"],
                 "_source": {**chunk, "embedding": vector.tolist()}}
                for chunk, vector in zip(pending, vectors)
            )
        if actions:
            t = perf_counter()
            success, errors = helpers.bulk(
                es, actions, chunk_size=chunk_batch,
                raise_on_error=True, max_retries=3,
            )
            if errors or success != len(actions):
                raise RuntimeError(
                    f"Bulk writes incomplete: {success}/{len(actions)}."
                )
            added += len(pending)
            updated_metadata += len(metadata_actions)
            bulk_s = perf_counter() - t

        for key, value in zip(totals, (
            chunking_s, lookup_s, embedding_s, bulk_s
        )):
            totals[key] += value
        print(
            f"Scanned={seen:,} already stored={skipped:,} newly indexed={added:,} "
            f"metadata updated={updated_metadata:,} | "
            f"batch seconds: chunk={chunking_s:.2f}, lookup={lookup_s:.2f}, "
            f"embed={embedding_s:.2f}, bulk={bulk_s:.2f}",
            flush=True,
        )

    es.indices.refresh(index=index)
    stored = es.count(index=index)["count"]
    if stored != seen:
        raise ValueError(
            f"Index has {stored} records but this pipeline expects {seen}; "
            "inspect before evaluation."
        )
    return {
        "expected_chunks": seen, "already_stored": skipped, "newly_indexed": added,
        "updated_metadata": updated_metadata,
        "stored_chunks": stored, "elapsed_s": perf_counter() - started, **totals,
    }
