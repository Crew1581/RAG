#!/usr/bin/env python3
import argparse
import os
import re
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from bs4 import BeautifulSoup


def read_sources(source_file: str) -> List[str]:
    with open(source_file, 'r', encoding='utf-8') as f:
        urls = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    return urls


def load_terms(terms_path: str) -> Dict[str, str]:
    with open(terms_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def fetch_html(url: str, timeout: int = 25) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (RAG KB Builder)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, 'html.parser')
    # Remove scripts/styles/nav
    for tag in soup(['script', 'style', 'nav', 'header', 'footer', 'noscript']):
        tag.decompose()
    # Fandom main content best-effort
    main = soup.find(id='mw-content-text') or soup
    text = main.get_text(separator='\n')
    # Normalize whitespace
    text = re.sub(r"\u00A0", " ", text)  # nbsp
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def build_replacement_regex(terms: Dict[str, str]) -> List[Tuple[re.Pattern, str]]:
    # Sort by length desc to avoid partial shadowing (e.g., Luke before Luke Skywalker)
    items = sorted(terms.items(), key=lambda kv: len(kv[0]), reverse=True)
    compiled: List[Tuple[re.Pattern, str]] = []
    for src, dst in items:
        # word-boundary-ish replace; allow hyphen/apostrophe within tokens
        pattern = re.compile(rf"(?i)(?<![\w\-']){re.escape(src)}(?![\w\-'])")
        compiled.append((pattern, dst))
    return compiled


def apply_replacements(text: str, replacements: List[Tuple[re.Pattern, str]]) -> str:
    for pattern, dst in replacements:
        text = pattern.sub(dst, text)
    return text


def filename_from_url(url: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", url.split('/')[-1])
    if not name:
        name = str(int(time.time()))
    if not name.lower().endswith('.txt'):
        name += '.txt'
    return name


def save_text(out_dir: str, filename: str, text: str, meta: Dict):
    os.makedirs(out_dir, exist_ok=True)
    path = Path(out_dir) / filename
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    # save sidecar metadata
    meta_path = Path(out_dir) / (filename + '.meta.json')
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)


def process_url(url: str, out_dir: str, replacements: List[Tuple[re.Pattern, str]]) -> Tuple[str, bool, str]:
    try:
        html = fetch_html(url)
        raw_text = html_to_text(html)
        replaced_text = apply_replacements(raw_text, replacements)
        fname = filename_from_url(url)
        meta = {"source_url": url, "original_length": len(raw_text), "final_length": len(replaced_text)}
        save_text(out_dir, fname, replaced_text, meta)
        return fname, True, ""
    except Exception as e:
        return "", False, str(e)


def main():
    parser = argparse.ArgumentParser(description="Prepare unique knowledge base from fandom pages with term replacements")
    parser.add_argument('--sources', required=True, help='Path to txt with page URLs (one per line)')
    parser.add_argument('--out-dir', required=True, help='Output directory for cleaned documents')
    parser.add_argument('--terms', required=True, help='Path to JSON terms map (original -> invented)')
    parser.add_argument('--limit', type=int, default=0, help='Optional limit of pages to process (0 = all)')
    args = parser.parse_args()

    urls = read_sources(args.sources)
    if args.limit and args.limit > 0:
        urls = urls[:args.limit]

    terms = load_terms(args.terms)
    replacements = build_replacement_regex(terms)

    os.makedirs(args.out_dir, exist_ok=True)

    ok = 0
    failed = 0
    errors: List[Dict] = []

    for idx, url in enumerate(urls, 1):
        fname, success, err = process_url(url, args.out_dir, replacements)
        if success:
            ok += 1
            print(f"[{idx}/{len(urls)}] OK -> {fname}")
        else:
            failed += 1
            errors.append({"url": url, "error": err})
            print(f"[{idx}/{len(urls)}] FAIL -> {url} :: {err}", file=sys.stderr)
        # politeness
        time.sleep(0.5)

    summary = {
        "timestamp": int(time.time()),
        "processed": len(urls),
        "ok": ok,
        "failed": failed,
        "errors": errors,
        "out_dir": args.out_dir
    }
    # log summary next to out_dir
    with open(os.path.join(args.out_dir, '_prepare_log.json'), 'w', encoding='utf-8') as lf:
        json.dump(summary, lf, ensure_ascii=False, indent=2)

    print(f"Done. OK={ok}, Failed={failed}, Output={args.out_dir}")


if __name__ == '__main__':
    main()
