| method | embedding_model | reranker_model | avg_time_ms | Precision@5 | Precision@10 | Recall@100 | MRR@10 | MRR@100 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | - | - | 65.23 | 0.5771 | 0.5314 | 0.1818 | 0.7360 | 0.7395 | 0.4828 |
| Dense | BAAI/bge-small-en-v1.5 | - | 103.57 | 0.7371 | 0.6914 | 0.2577 | 0.9333 | 0.9333 | 0.6607 |
| Dense + reranker | BAAI/bge-small-en-v1.5 | cross-encoder/ms-marco-MiniLM-L6-v2 | 1228.30 | 0.7486 | 0.6914 | 0.2653 | 0.9381 | 0.9381 | 0.6404 |
| Dense + reranker | BAAI/bge-small-en-v1.5 | BAAI/bge-reranker-v2-m3 | 2567.97 | 0.8629 | 0.7914 | 0.3188 | 0.9571 | 0.9571 | 0.7426 |
| Hybrid | BAAI/bge-small-en-v1.5 | - | 152.34 | 0.7486 | 0.6971 | 0.2688 | 0.9005 | 0.9005 | 0.6536 |
| Hybrid + reranker | BAAI/bge-small-en-v1.5 | cross-encoder/ms-marco-MiniLM-L6-v2 | 1304.90 | 0.7657 | 0.7057 | 0.2749 | 0.9429 | 0.9429 | 0.6503 |
| Hybrid + reranker | BAAI/bge-small-en-v1.5 | BAAI/bge-reranker-v2-m3 | 2597.97 | 0.8571 | 0.7886 | 0.3311 | 0.9714 | 0.9714 | 0.7442 |
