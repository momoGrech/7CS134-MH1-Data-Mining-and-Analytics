"""BM25, dense, and hybrid retrieval with optional cross-encoder reranking."""

from functools import lru_cache

from . import config as cfg

SOURCE_FIELDS = [
    "chunk_id", "doc_id", "title", "section", "text", "doi", "date"
]


@lru_cache(maxsize=1)
def get_es():
    from .indexer import create_es_client

    return create_es_client()


@lru_cache(maxsize=1)
def get_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(cfg.EMBEDDING_MODEL, device=device)
    model.float()
    model.tokenizer.truncation_side = "right"
    return model


@lru_cache(maxsize=2)
def get_reranker(model_name=None, max_length=None):
    """Cache explicit model choices without changing the application's defaults."""
    import torch
    from sentence_transformers import CrossEncoder

    model_name = cfg.RERANKER_MODEL if model_name is None else model_name
    if max_length is None:
        max_length = (
            512 if model_name == "cross-encoder/ms-marco-MiniLM-L6-v2"
            else cfg.RERANKER_MAX_LENGTH
        )
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Provide a nonempty reranker model name")
    if type(max_length) is not int or max_length < 1:
        raise ValueError("Reranker max_length must be a positive integer")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(
        model_name,
        device=device,
        max_length=max_length,
    )
    if device == "cuda":
        model.model.half()
    return model


def reranker_pair(question, passage, reranker_model=None):
    """Bound a complete pair and report question/passage shortening."""
    model = get_reranker() if reranker_model is None else reranker_model
    tok = model.tokenizer
    max_len = model.max_seq_length
    q_ids = tok.encode(question, add_special_tokens=False)
    q_text = tok.decode(q_ids[:96], skip_special_tokens=True)
    q_length = len(tok.encode(q_text, add_special_tokens=False))
    p_ids = tok.encode(passage, add_special_tokens=False)
    budget = max_len - q_length - tok.num_special_tokens_to_add(pair=True)
    if budget < 0:
        raise ValueError("Question leaves no room in the reranker input budget")
    p_text = tok.decode(p_ids[:budget], skip_special_tokens=True)
    while len(tok(q_text, p_text, truncation=False)["input_ids"]) > max_len:
        budget -= 1
        if budget < 0:
            raise ValueError("Question exceeds the reranker input budget")
        p_text = tok.decode(p_ids[:budget], skip_special_tokens=True)
    return (q_text, p_text), len(q_ids) > 96, len(p_ids) > budget


def retrieve(
    question,
    mode="hybrid",
    rerank=True,
    limit=6,
    candidate_k=50,
    bm25_title=None,
    *,
    es=None,
    index=None,
    embedder=None,
    reranker_model=None,
):
    if mode not in {"bm25", "dense", "hybrid"}:
        raise ValueError("mode must be bm25, dense, or hybrid")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Provide a nonempty question")
    if any(
        type(n) is not int or not 1 <= n <= 10000
        for n in (limit, candidate_k)
    ):
        raise ValueError("limit and candidate_k must be integers from 1 to 10000")
    if bm25_title is not None and not isinstance(bm25_title, str):
        raise TypeError("bm25_title must be a string or None")

    es = get_es() if es is None else es
    index = cfg.INDEX if index is None else index
    question = question.strip()
    depth = max(candidate_k, limit)
    lists = []

    if mode in {"bm25", "hybrid"}:
        should_clauses = []
        if bm25_title and bm25_title.strip():
            should_clauses.append({
                "multi_match": {
                    "query": bm25_title.strip(),
                    "fields": ["title^3", "abstract^1.5"],
                    "type": "most_fields",
                    "boost": 3.0,
                }
            })
        should_clauses.append({
            "multi_match": {
                "query": question,
                "fields": ["title^1.5", "abstract"],
                "type": "most_fields",
                "boost": 1.0,
            }
        })
        lists.append(es.search(
            index=index,
            size=depth,
            source=SOURCE_FIELDS,
            query={"bool": {"should": should_clauses}},
        )["hits"]["hits"])

    if mode in {"dense", "hybrid"}:
        model = get_embedder() if embedder is None else embedder
        query_text = (
            "Represent this sentence for searching relevant passages: " + question
        )
        if len(model.tokenizer.encode(query_text)) > model.max_seq_length:
            raise ValueError("Question exceeds the BGE input budget; shorten it")
        vector = model.encode(query_text, normalize_embeddings=True).tolist()
        lists.append(es.search(
            index=index,
            size=depth,
            source=SOURCE_FIELDS,
            knn={
                "field": "embedding",
                "query_vector": vector,
                "k": depth,
                "num_candidates": min(10000, max(200, 4 * depth)),
            },
        )["hits"]["hits"])

    if mode == "hybrid":
        fused = {}
        for hits in lists:
            for rank, hit in enumerate(hits, start=1):
                item = fused.setdefault(hit["_id"], dict(hit, _rrf_score=0.0))
                item["_rrf_score"] += 1.0 / (60 + rank)
        hits = list(fused.values())
        for hit in hits:
            hit["_score"] = hit["_rrf_score"]
    else:
        hits = [dict(hit) for hit in lists[0]]
    hits.sort(key=lambda hit: (-float(hit["_score"]), hit["_id"]))
    pool = hits[:depth]

    if rerank and pool:
        model = get_reranker() if reranker_model is None else reranker_model
        prepared = [
            reranker_pair(question, hit["_source"]["text"], model)
            for hit in pool
        ]
        scores = model.predict(
            [item[0] for item in prepared],
            batch_size=cfg.RERANKER_BATCH_SIZE,
        )
        if len(scores) != len(pool):
            raise RuntimeError("Reranker score count does not match candidate count")
        for hit, score, (_, q_short, p_short) in zip(pool, scores, prepared):
            hit["_rerank_score"] = hit["_score"] = float(score)
            hit["_reranker_truncated"] = q_short or p_short
        shortened = sum(hit["_reranker_truncated"] for hit in pool)
        if shortened:
            print(
                f"Reranker shortened {shortened}/{len(pool)} question/passage "
                "pairs; log this in the experiment trace."
            )
        pool.sort(key=lambda hit: (-hit["_score"], hit["_id"]))
    return pool[:limit]
