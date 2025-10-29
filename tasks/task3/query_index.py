#!/usr/bin/env python3
import argparse
import os
import json
from typing import List, Dict, Any

import numpy as np
import faiss
from fastembed.embedding import TextEmbedding


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def load_index(index_dir: str):
    index_path = os.path.join(index_dir, 'faiss.index')
    corpus_path = os.path.join(index_dir, 'corpus.jsonl')
    meta_path = os.path.join(index_dir, 'index_meta.json')

    index = faiss.read_index(index_path)
    corpus: List[Dict[str, Any]] = []
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            corpus.append(json.loads(line))
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    return index, corpus, meta


def embed_query(query: str, model_name: str) -> np.ndarray:
    embedder = TextEmbedding(model_name)
    vec = list(embedder.embed([query]))[0]
    vec = np.asarray([vec], dtype='float32')
    vec = normalize_rows(vec)
    return vec


def main():
    parser = argparse.ArgumentParser(description='Query FAISS index')
    parser.add_argument('--index-dir', required=True)
    parser.add_argument('--model', default='BAAI/bge-base-en-v1.5')
    parser.add_argument('--query', required=True)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()

    index, corpus, meta = load_index(args.index_dir)
    qvec = embed_query(args.query, args.model)
    scores, idxs = index.search(qvec, args.top_k)

    results = []
    for pos, (i, score) in enumerate(zip(idxs[0], scores[0]), 1):
        item = corpus[i]
        results.append({
            "rank": pos,
            "score": float(score),
            "id": item['id'],
            "source": item['source'],
            "chunk_index": item['chunk_index'],
            "preview": item['text'][:200]
        })

    output = {
        "query": args.query,
        "top_k": args.top_k,
        "index_meta": meta,
        "results": results
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
