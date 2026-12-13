# rag-mmr-diversifier

Maximal Marginal Relevance selector balancing relevance and diversity across retrieved chunks.
Built with Python for RAG pipelines and local search, it is designed to run locally and be exercised entirely offline in tests.

## Problem

Top-k by relevance alone returns near-duplicates. MMR trades a little relevance for coverage by penalizing similarity to already selected chunks.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Diversify candidates:

```bash
rag-mmr-diversifier candidates.jsonl --top-k 5 --lambda 0.7 --json
```

3. Python API:

```python
from rag_mmr_diversifier import Candidate, mmr_select

selected = mmr_select([Candidate("a", "sqlite wal", 1.0)], top_k=1)
```

## Architecture

Token-count cosine similarity estimates redundancy. Each round picks the candidate maximizing `lambda * relevance - (1 - lambda) * max_similarity_to_selected`.

## Usage

CLI flags: positional `corpus`, `--top-k`, `--lambda`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
