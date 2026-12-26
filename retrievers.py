import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).parent

CHUNKS_FILE = BASE_DIR / "chunks.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60



def load_chunks():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {CHUNKS_FILE}. "
            "Run chunks.py first."
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks.json must contain a non-empty list.")

    for chunk in chunks:
        if not all(key in chunk for key in ("id", "source", "text")):
            raise ValueError(
                "Every chunk must contain id, source, and text."
            )

    return chunks


CHUNKS = load_chunks()



_model = None


def get_model():

    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL)

    return _model


def embed(texts):

    model = get_model()

    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )



_chunk_vectors = None


def get_chunk_vectors():

    global _chunk_vectors

    if _chunk_vectors is None:
        texts = [chunk["text"] for chunk in CHUNKS]

        _chunk_vectors = embed(texts)

    return _chunk_vectors


def vector_ranking(question):

    question_vector = embed([question])[0]

    vectors = get_chunk_vectors()

    scores = vectors @ question_vector

    ranked_indices = np.argsort(-scores, kind="stable")

    return ranked_indices.tolist()



def tokenize(text):

    return re.findall(r"\b\w+\b", text.lower())


_bm25 = None


def get_bm25():

    global _bm25

    if _bm25 is None:
        tokenized_chunks = [
            tokenize(chunk["text"])
            for chunk in CHUNKS
        ]

        _bm25 = BM25Okapi(tokenized_chunks)

    return _bm25


def keyword_ranking(question):

    bm25 = get_bm25()

    question_tokens = tokenize(question)

    scores = bm25.get_scores(question_tokens)

    ranked_indices = np.argsort(-scores, kind="stable")

    return ranked_indices.tolist()


# V0: VECTOR-ONLY RETRIEVAL

def retrieve_v0(question, k=DEFAULT_TOP_K):

    ranking = vector_ranking(question)

    return [
        CHUNKS[index]
        for index in ranking[:k]
    ]


# V1: HYBRID RETRIEVAL


def retrieve_v1(
    question,
    k=DEFAULT_TOP_K,
    rrf_k=DEFAULT_RRF_K
):
    """
    Hybrid retriever.

    Combines:
    1. Vector ranking
    2. BM25 keyword ranking

    Reciprocal Rank Fusion combines both rankings.
    """

    vector_results = vector_ranking(question)

    keyword_results = keyword_ranking(question)

    fused_scores = {}

    rankings = [
        vector_results,
        keyword_results
    ]

    for ranking in rankings:

        for rank, index in enumerate(ranking, start=1):

            score = 1 / (rrf_k + rank)

            fused_scores[index] = (
                fused_scores.get(index, 0) + score
            )

    best_indices = sorted(
        fused_scores,
        key=lambda index: fused_scores[index],
        reverse=True
    )[:k]

    return [
        CHUNKS[index]
        for index in best_indices
    ]


RETRIEVERS = {
    "v0": retrieve_v0,
    "v1": retrieve_v1
}


def retrieve(question, k=DEFAULT_TOP_K, version="v0"):
    """
    Common interface for both retrievers.

    Select version='v0' for vector search.
    Select version='v1' for hybrid search.
    """

    if version not in RETRIEVERS:
        raise ValueError(
            f"Unknown retriever: {version}. "
            "Choose 'v0' or 'v1'."
        )

    return RETRIEVERS[version](question, k)