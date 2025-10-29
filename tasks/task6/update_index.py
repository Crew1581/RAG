#!/usr/bin/env python3
import argparse
import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from fastembed.embedding import TextEmbedding


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def list_source_files(source_dir: str) -> List[Path]:
    return [p for p in Path(source_dir).glob('*.txt')]


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - chunk_overlap)
    return chunks


def embed_texts(model_name: str, texts: List[str], batch_size: int = 64) -> np.ndarray:
    embedder = TextEmbedding(model_name)
    vecs: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        vecs.extend(list(embedder.embed(batch)))
    arr = np.asarray(vecs, dtype='float32')
    return normalize_rows(arr)


def save_jsonl(path: Path, rows: List[Dict[str, Any]]):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def log_update(log_path: Path, record: Dict[str, Any]):
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def full_rebuild(source_dir: str, index_dir: str, model_name: str) -> Dict[str, Any]:
    t0 = time.time()
    files = list_source_files(source_dir)
    corpus: List[Dict[str, Any]] = []
    texts: List[str] = []
    for p in files:
        raw = p.read_text(encoding='utf-8', errors='ignore').strip()
        for idx, ch in enumerate(chunk_text(raw)):
            corpus.append({
                'id': f'{p}::chunk_{idx}',
                'text': ch,
                'source': str(p),
                'meta': {},
                'chunk_index': idx
            })
            texts.append(ch)
    emb_t0 = time.time()
    vecs = embed_texts(model_name, texts) if texts else np.zeros((0, 768), dtype='float32')
    emb_t1 = time.time()

    dim = vecs.shape[1] if vecs.size else 768
    index = faiss.IndexFlatIP(dim)
    if vecs.size:
        index.add(vecs)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, 'faiss.index'))
    save_jsonl(Path(index_dir) / 'corpus.jsonl', corpus)
    with open(os.path.join(index_dir, 'index_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'kb_dir': source_dir,
            'model': model_name,
            'chunk_size': 800,
            'chunk_overlap': 150,
            'num_docs': len(files),
            'num_chunks': len(texts),
            'embed_time_sec': round(emb_t1 - emb_t0, 3),
            'total_time_sec': round(time.time() - t0, 3)
        }, f, ensure_ascii=False, indent=2)

    return {
        'mode': 'full',
        'files_scanned': len(files),
        'files_new': len(files),
        'files_changed': 0,
        'chunks_total': len(texts),
        'embed_time_sec': round(emb_t1 - emb_t0, 3),
        'total_time_sec': round(time.time() - t0, 3)
    }


def incremental_update(source_dir: str, index_dir: str, model_name: str, dry_run: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    corpus_path = Path(index_dir) / 'corpus.jsonl'
    meta_path = Path(index_dir) / 'index_meta.json'
    index_path = Path(index_dir) / 'faiss.index'

    index = faiss.read_index(str(index_path))
    existing = []
    if corpus_path.exists():
        with open(corpus_path, 'r', encoding='utf-8') as f:
            existing = [json.loads(l) for l in f]
    known_ids = set(r['id'] for r in existing)

    files = list_source_files(source_dir)
    new_rows: List[Dict[str, Any]] = []
    texts: List[str] = []
    files_new = 0
    files_changed = 0

    for p in files:
        raw = p.read_text(encoding='utf-8', errors='ignore').strip()
        # простой механизм изменения: всегда добавляем, если ни одного чанка ещё нет
        base_id = f'{p}::'
        if not any(r['id'].startswith(str(p) + '::') for r in existing):
            files_new += 1
            chs = chunk_text(raw)
            for idx, ch in enumerate(chs):
                rid = f'{p}::chunk_{idx}'
                new_rows.append({'id': rid, 'text': ch, 'source': str(p), 'meta': {}, 'chunk_index': idx})
                texts.append(ch)
        else:
            # упрощённо: если размер файла изменился, считаем changed и добавляем новую версию чанков
            old_size = sum(len(r['text']) for r in existing if r['source'] == str(p))
            if len(raw) != old_size:
                files_changed += 1
                chs = chunk_text(raw)
                for idx, ch in enumerate(chs):
                    rid = f'{p}::chunk_{idx}'
                    new_rows.append({'id': rid, 'text': ch, 'source': str(p), 'meta': {}, 'chunk_index': idx})
                    texts.append(ch)

    emb_t0 = time.time()
    if dry_run:
        # пропускаем эмбеддинг и запись индекса/корпуса
        emb_t1 = emb_t0
        total_chunks = json.loads(meta_path.read_text(encoding='utf-8'))['num_chunks'] if meta_path.exists() else 0
    else:
        vecs = embed_texts(model_name, texts) if texts else np.zeros((0, 768), dtype='float32')
        emb_t1 = time.time()

        if vecs.size:
            index.add(vecs)

        # append corpus
        with open(corpus_path, 'a', encoding='utf-8') as f:
            for r in new_rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

        # update meta
        meta = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        meta['num_chunks'] = meta.get('num_chunks', 0) + len(texts)
        meta['kb_dir'] = source_dir
        meta['model'] = model_name
        meta['chunk_size'] = 800
        meta['chunk_overlap'] = 150
        meta['total_time_sec'] = round(time.time() - t0, 3)
        meta['embed_time_sec'] = round(emb_t1 - emb_t0, 3)

        faiss.write_index(index, str(index_path))
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        total_chunks = meta.get('num_chunks')

    return {
        'mode': 'incremental',
        'files_scanned': len(files),
        'files_new': files_new,
        'files_changed': files_changed,
        'chunks_total': total_chunks,
        'embed_time_sec': round(emb_t1 - emb_t0, 3),
        'total_time_sec': round(time.time() - t0, 3)
    }


def main():
    ap = argparse.ArgumentParser(description='Daily index update tool')
    ap.add_argument('--source-dir', required=True)
    ap.add_argument('--index-dir', required=True)
    ap.add_argument('--model', default='BAAI/bge-base-en-v1.5')
    ap.add_argument('--mode', choices=['full','incremental'], default='incremental')
    ap.add_argument('--log', default='tasks/task6/update_logs.jsonl')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log), exist_ok=True)

    try:
        if args.mode == 'full':
            summary = full_rebuild(args.source_dir, args.index_dir, args.model)
        else:
            summary = incremental_update(args.source_dir, args.index_dir, args.model, dry_run=args.dry_run)
        if args.dry_run:
            summary['dry_run'] = True
        summary['timestamp'] = int(time.time())
        log_update(Path(args.log), summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except Exception as e:
        err = {'timestamp': int(time.time()), 'error': str(e)}
        log_update(Path(args.log), err)
        raise


if __name__ == '__main__':
    main()
