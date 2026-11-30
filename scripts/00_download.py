#!/usr/bin/env python3
"""Download the dataset and the two pretrained retrieval models from Hugging Face.

Uses only the standard library. Every repository is pinned to a commit hash so a
later run fetches byte-identical files. Files that already exist with the right
size are skipped, and partial downloads are resumed.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "download_lock.json"
HUB = "https://huggingface.co"

# (kind, repo id, local directory)
REPOS = [
    ("datasets", "yixuantt/MultiHopRAG", "data/raw"),
    ("models", "BAAI/bge-small-en-v1.5", "models/bge-small-en-v1.5"),
    ("models", "cross-encoder/ms-marco-MiniLM-L6-v2", "models/ms-marco-MiniLM-L6-v2"),
]

# Weight formats we do not use.
SKIP_PREFIXES = ("onnx/", "openvino/")
SKIP_SUFFIXES = (".bin", ".h5", ".msgpack", ".ot", ".onnx")


def get_json(url: str, attempts: int = 8):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if attempt == attempts - 1:
                raise
            print(f"  retry {attempt + 1} for {url}: {e}", flush=True)
            time.sleep(3)


def fetch(url: str, dest: Path, size: int, attempts: int = 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return
    part = dest.with_name(dest.name + ".part")
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(part, mode) as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"  retry {attempt + 1} for {dest.name}: {e}", flush=True)
            time.sleep(3)
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"incomplete download: {dest}")
    part.replace(dest)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    only = sys.argv[1:]  # optional substring filter on repo ids
    for kind, repo, local in REPOS:
        if only and not any(s in repo for s in only):
            continue
        api = f"{HUB}/api/{kind}/{repo}"
        revision = lock.get(repo, {}).get("revision") or get_json(api)["sha"]
        tree = get_json(f"{api}/tree/{revision}?recursive=true")
        files = [
            f for f in tree
            if f["type"] == "file"
            and not f["path"].startswith(SKIP_PREFIXES)
            and not f["path"].endswith(SKIP_SUFFIXES)
            and f["path"] != ".gitattributes"
        ]
        prefix = f"{HUB}/datasets/{repo}" if kind == "datasets" else f"{HUB}/{repo}"
        hashes = {}
        for f in files:
            dest = ROOT / local / f["path"]
            print(f"{repo}: {f['path']} ({f['size'] / 1e6:.1f} MB)", flush=True)
            fetch(f"{prefix}/resolve/{revision}/{f['path']}", dest, f["size"])
            digest = sha256(dest)
            expected = lock.get(repo, {}).get("sha256", {}).get(f["path"])
            if expected and expected != digest:
                raise RuntimeError(f"checksum mismatch for {dest}")
            hashes[f["path"]] = digest
        lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
        lock[repo] = {"revision": revision, "sha256": hashes}
        LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        print(f"done: {repo} @ {revision}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
