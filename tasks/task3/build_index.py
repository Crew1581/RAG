#!/usr/bin/env python3
import argparse
import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import faiss
from tqdm import tqdm
from fastembed.embedding import TextEmbedding


def read_documents(kb_dir: str) -> List[Dict[str, Any]]:
    docs = []
    for p in Path(kb_dir).glob('*.txt'):
        with open(p, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read().strip()
        meta_path = Path(str(p) + '.meta.json')
        meta = {}
        if meta_path.exists():
            try:
                with open(meta_path, 'r', encoding='utf-8') as mf:
                    meta = json.load(mf)
            except Exception:
                meta = {}
        docs.append({"path": str(p), "text": text, "meta": meta})
    return docs


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - chunk_overlap)
    return chunks


def build_corpus(docs: List[Dict[str, Any]], chunk_size: int, chunk_overlap: int) -> List[Dict[str, Any]]:
    corpus: List[Dict[str, Any]] = []
    for d in docs:
        chunks = chunk_text(d['text'], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, ch in enumerate(chunks):
            corpus.append({
                "id": f"{d['path']}::chunk_{idx}",
                "text": ch,
                "source": d['path'],
                "meta": d.get('meta', {}),
                "chunk_index": idx
            })
    return corpus


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def embed_texts(texts: List[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    embedder = TextEmbedding(model_name)
    vectors: List[List[float]] = []
    for batch_start in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[batch_start: batch_start + batch_size]
        embs_iter = embedder.embed(batch)
        # fastembed returns generator of vectors per call
        batch_vecs = list(embs_iter)
        vectors.extend(batch_vecs)
    arr = np.asarray(vectors, dtype='float32')
    arr = normalize_rows(arr)
    return arr


def save_index(out_dir: str, index: faiss.Index, meta: Dict[str, Any], corpus: List[Dict[str, Any]]):
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, 'faiss.index'))
    with open(os.path.join(out_dir, 'index_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, 'corpus.jsonl'), 'w', encoding='utf-8') as f:
        for item in corpus:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Build FAISS index from knowledge base')
    parser.add_argument('--kb-dir', required=True, help='Directory with prepared .txt docs')
    parser.add_argument('--out-dir', required=True, help='Output directory for index files')
    parser.add_argument('--model', default='BAAI/bge-base-en-v1.5', help='FastEmbed model name')
    parser.add_argument('--chunk-size', type=int, default=800)
    parser.add_argument('--chunk-overlap', type=int, default=150)
    args = parser.parse_args()

    t0 = time.time()
    docs = read_documents(args.kb_dir)
    corpus = build_corpus(docs, args.chunk_size, args.chunk_overlap)
    texts = [c['text'] for c in corpus]

    print(f"Docs: {len(docs)}, Chunks: {len(texts)}")

    emb_t0 = time.time()
    vectors = embed_texts(texts, args.model)
    emb_t1 = time.time()

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    t1 = time.time()

    meta = {
        "kb_dir": args.kb_dir,
        "model": args.model,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "num_docs": len(docs),
        "num_chunks": len(texts),
        "embed_time_sec": round(emb_t1 - emb_t0, 3),
        "total_time_sec": round(t1 - t0, 3)
    }

    save_index(args.out_dir, index, meta, corpus)
    print("Index saved to:", args.out_dir)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
