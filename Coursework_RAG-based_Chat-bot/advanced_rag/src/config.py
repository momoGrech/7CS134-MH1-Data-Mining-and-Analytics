"""Shared configuration without service initialization."""

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(
    os.getenv("DATA_DIR", str(PROJECT_DIR / "data"))
).expanduser()

RAW_PATH = DATA_DIR / "cord19_round2_raw.csv"
CORPUS_PATH = DATA_DIR / "cord19_round2.csv"
QUERIES_PATH = DATA_DIR / "cord19_round2_queries.csv"
RESIDUAL_QRELS_PATH = DATA_DIR / "cord19_round2_qrels_residual.csv"
CUMULATIVE_QRELS_PATH = DATA_DIR / "cord19_round2_qrels_cumulative.csv"

DATASET_ID = "cord19/trec-covid/round2"
CUMULATIVE_QRELS_URL = (
    "https://ir.nist.gov/covidSubmit/data/qrels-covid_d2_j0.5-2.txt"
)

INDEX = os.getenv(
    "INDEX", "cord19_round2_bge_small_whole_bm25fix_v1"
).strip()

ES_URL = os.getenv(
    "ES_URL", "http://elasticsearch:9200"
).strip()

OLLAMA_URL = os.getenv(
    "OLLAMA_URL", "http://ollama:11434"
).strip().rstrip("/")

SQLITE_PATH = Path(
    os.getenv("SQLITE_PATH", str(DATA_DIR / "chat.sqlite3"))
).expanduser()

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VECTOR_DIMS = 384

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LENGTH = 1024
RERANKER_BATCH_SIZE = 32

LLM_MODEL = os.getenv(
    "LLM_MODEL", "qwen3:8b-q4_K_M"
).strip()

GENERATION_TOKENIZER_ID = "Qwen/Qwen3-8B"
CONTEXT_TOKENS = 8192
MAX_ANSWER_TOKENS = 768
TOKEN_SAFETY_MARGIN = 512

ABSTAIN = "I cannot answer this from the retrieved abstracts."


def validate_generation_settings():
    if not LLM_MODEL or not OLLAMA_URL:
        raise ValueError("LLM_MODEL and OLLAMA_URL must be nonempty")

    for name, value in (
        ("CONTEXT_TOKENS", CONTEXT_TOKENS),
        ("MAX_ANSWER_TOKENS", MAX_ANSWER_TOKENS),
        ("TOKEN_SAFETY_MARGIN", TOKEN_SAFETY_MARGIN),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if MAX_ANSWER_TOKENS + TOKEN_SAFETY_MARGIN >= CONTEXT_TOKENS:
        raise ValueError(
            "Leave context room for the prompt, output and safety margin"
        )

    if LLM_MODEL.split(":", 1)[0].split("/")[-1] != "qwen3":
        raise ValueError(
            "Configure a matching tokenizer before changing model family"
        )
