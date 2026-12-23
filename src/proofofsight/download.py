"""Downloads the manifest's clips over HTTPS, resuming partial files."""

import argparse
import hashlib
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config as cfg
from . import manifest

VIDEO = cfg.DATA / "video"


def path_for(clip: str):
    return VIDEO / f"{clip}.avi"


def checksum(path, etag: str) -> str:
    """S3's ETag: the file's MD5, or for multipart uploads the MD5 of its 8 MiB parts' MD5s."""
    with path.open("rb") as f:
        if "-" not in etag:
            return hashlib.file_digest(f, "md5").hexdigest()
        parts = [hashlib.md5(b).digest() for b in iter(lambda: f.read(8 << 20), b"")]
    return f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}"


def fetch(item: dict, tries: int = 8) -> str:
    path = path_for(item["clip"])
    if path.exists() and path.stat().st_size == item["size"]:
        return "already here"
    part = path.with_suffix(".part")
    start = part.stat().st_size if part.exists() else 0
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have >= item["size"]:
            break
        request = urllib.request.Request(cfg.BUCKET + item["key"])
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                if have and r.status != 206:
                    raise OSError(f"server ignored the resume request (HTTP {r.status})")
                with part.open("ab") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
        except OSError as error:
            if attempt == tries - 1:
                raise
            print(f"{item['clip']}: {error}; retrying", flush=True)
            time.sleep(min(60, 2**attempt))
    if part.stat().st_size != item["size"]:
        raise OSError(f"{item['clip']}: got {part.stat().st_size} of {item['size']} bytes")
    if checksum(part, item["etag"]) != item["etag"]:
        part.unlink()
        raise OSError(f"{item['clip']}: checksum mismatch, partial file removed")
    os.replace(part, path)
    return f"resumed at {start / 1e6:.0f} MB" if start else "downloaded"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["development", "held_out"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cameras = manifest.load()["cameras"]
    items = [c for s in args.splits for v in cameras.values() if v["split"] == s for c in v["clips"]]
    on_disk = {p.stem for p in VIDEO.glob("*.avi")} if VIDEO.exists() else set()
    listed = {c["clip"]: c["size"] for v in cameras.values() for c in v["clips"]}
    total = sum(c["size"] for c in items)
    total += sum(listed.get(name, 0) for name in on_disk - {c["clip"] for c in items})
    if total > cfg.DOWNLOAD_CAP:
        raise SystemExit(f"{total / 1e9:.1f} GB would exceed the download cap")
    VIDEO.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} clips, {total / 1e9:.2f} GB", flush=True)
    failed, began = 0, time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(fetch, item): item["clip"] for item in items}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                result = job.result()
            except OSError as error:
                failed += 1
                result = f"FAILED {error}"
            print(f"[{n}/{len(items)} {time.time() - began:.0f}s] {jobs[job]}: {result}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
