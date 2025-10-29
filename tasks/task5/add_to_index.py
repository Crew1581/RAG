#!/usr/bin/env python3
import argparse
import os
import json
from pathlib import Path
from typing import Dict, Any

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
    corpus = []
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            corpus.append(json.loads(line))
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    return index, corpus, meta, corpus_path, index_path, meta_path


def embed_file(path: str, model_name: str) -> np.ndarray:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read().strip()
    embedder = TextEmbedding(model_name)
    vec = list(embedder.embed([text]))[0]
    arr = np.asarray([vec], dtype='float32')
    return normalize_rows(arr), text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', required=True)
    ap.add_argument('--index-dir', required=True)
    ap.add_argument('--model', default='BAAI/bge-base-en-v1.5')
    args = ap.parse_args()

    index, corpus, meta, corpus_path, index_path, meta_path = load_index(args.index_dir)
    vec, text = embed_file(args.file, args.model)

    new_id = f"{args.file}::chunk_0"
    corpus.append({
        'id': new_id,
        'text': text,
        'source': args.file,
        'meta': {},
        'chunk_index': 0
    })

    index.add(vec)

    # save
    faiss.write_index(index, index_path)
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for item in corpus:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    meta['num_chunks'] = meta.get('num_chunks', 0) + 1
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print('Appended to index:', args.file)


if __name__ == '__main__':
    main()
