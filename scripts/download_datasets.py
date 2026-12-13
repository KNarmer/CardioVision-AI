#!/usr/bin/env python3
"""Download the CardioVision AI training datasets onto YOUR machine.

    python scripts/download_datasets.py --list
    python scripts/download_datasets.py hvsmr2                 # Figshare, automatic
    python scripts/download_datasets.py vmr                    # from data/raw/vmr/urls.txt
    python scripts/download_datasets.py --kaggle owner/slug --dest my_folder

Downloads go to data/raw/<dest>/, are verified against published MD5 checksums when
available, and zip archives are extracted safely. Re-running skips finished files.
Only the Python standard library + PyYAML are needed (Kaggle also needs `pip install kaggle`
and an API token in ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REGISTRY = Path(__file__).with_name("datasets.yaml")
FIGSHARE_API = "https://api.figshare.com/v2"
UA = {"User-Agent": "CardioVision-AI-dataset-downloader"}


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode())


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int | None = None, md5: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or md5sum(dest) == md5):
        print(f"  ✓ {dest.name} (already downloaded)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        total = size or int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  ↓ {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    if md5 and md5sum(tmp) != md5:
        tmp.unlink()
        raise RuntimeError(f"Checksum mismatch for {dest.name}; deleted. Try again.")
    tmp.replace(dest)
    return dest


def safe_extract(archive: Path, out: Path) -> None:
    out = out.resolve()
    with zipfile.ZipFile(archive) as zf:
        for m in zf.infolist():
            if not str((out / m.filename).resolve()).startswith(str(out)):
                raise RuntimeError(f"Unsafe path in {archive.name}: {m.filename}")
        marker = out / f".extracted_{archive.stem}"
        if marker.exists():
            return
        print(f"  ⇢ extracting {archive.name}")
        zf.extractall(out)
        marker.touch()


def figshare_article(article_id: int, dest: Path) -> None:
    files = get_json(f"{FIGSHARE_API}/articles/{article_id}/files")
    for f in files:
        path = download(f["download_url"], dest / f["name"], f.get("size"), f.get("computed_md5") or None)
        if path.suffix == ".zip":
            safe_extract(path, dest)


def figshare_collection(collection_id: int, dest: Path, include: list[str]) -> None:
    articles = get_json(f"{FIGSHARE_API}/collections/{collection_id}/articles?page_size=100")
    chosen = [a for a in articles if not include or any(s.lower() in a["title"].lower() for s in include)]
    print(f"  Collection has {len(articles)} article(s); downloading {len(chosen)}:")
    for a in chosen:
        print(f"  • {a['title']} (id {a['id']})")
        figshare_article(a["id"], dest)


def kaggle(slug: str, dest: Path) -> None:
    if shutil.which("kaggle") is None:
        raise SystemExit("Kaggle CLI not found: pip install kaggle, then add your API token "
                         "(kaggle.com → Settings → API → Create New Token).")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"], check=True)


def url_list(urls_file: Path, dest: Path) -> None:
    if not urls_file.exists():
        urls_file.parent.mkdir(parents=True, exist_ok=True)
        urls_file.write_text("# One download URL per line (copied from the dataset website)\n")
        raise SystemExit(f"Add download URLs to {urls_file} and run again.")
    for line in urls_file.read_text().splitlines():
        url = line.strip()
        if not url or url.startswith("#"):
            continue
        name = url.rstrip("/").split("/")[-1].split("?")[0] or "download.zip"
        path = download(url, dest / name)
        if path.suffix == ".zip":
            safe_extract(path, dest)


def run(key: str, spec: dict) -> None:
    dest = RAW / spec["dest"]
    print(f"\n▶ {spec['title']}\n  → {dest}")
    if spec.get("citation"):
        print(f"  Cite: {' '.join(str(spec['citation']).split())}")
    if spec.get("license"):
        print(f"  License: {spec['license']}")
    method = spec["method"]
    if method == "figshare_collection":
        figshare_collection(int(spec["collection_id"]), dest, spec.get("include_titles") or [])
    elif method == "figshare_article":
        figshare_article(int(spec["article_id"]), dest)
    elif method == "kaggle":
        kaggle(spec["slug"], dest)
    elif method == "urls":
        url_list(ROOT / spec["urls_file"], dest)
    elif method == "manual":
        dest.mkdir(parents=True, exist_ok=True)
        print("  This dataset requires a manual step:\n  " + " ".join(str(spec["instructions"]).split()))
        return
    else:
        raise SystemExit(f"Unknown method '{method}' for {key}")
    print(f"  Done: {key}")


def main(argv=None):
    registry = yaml.safe_load(REGISTRY.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help=f"one or more of: {', '.join(registry)}")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true", help="every automatic dataset")
    ap.add_argument("--kaggle", metavar="OWNER/SLUG", help="download any Kaggle dataset")
    ap.add_argument("--dest", default="kaggle", help="folder under data/raw for --kaggle")
    args = ap.parse_args(argv)

    if args.list or not (args.datasets or args.all or args.kaggle):
        for k, v in registry.items():
            print(f"{k:24s} [{v['method']:19s}] {v['title']}")
        return
    if args.kaggle:
        kaggle(args.kaggle, RAW / args.dest)
    keys = [k for k, v in registry.items() if v["method"] != "manual"] if args.all else args.datasets
    for k in keys:
        if k not in registry:
            sys.exit(f"Unknown dataset '{k}'. Use --list.")
        run(k, registry[k])


if __name__ == "__main__":
    main()
