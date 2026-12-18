"""
Download the public data this project uses into data/.
Files that are already present and pass their checksum are skipped, so it is safe to re-run.

Run:  python download_data.py
"""
from pathlib import Path
import hashlib
import shutil
import time
import urllib.request
import zipfile

DATA = Path(__file__).resolve().parent / "data"

FILES = [
    # BCCD pinned to a fixed commit, so the images can never change under us
    ("bccd.zip", "https://github.com/Shenggan/BCCD_Dataset/archive/d272fb14cdff6e473fafeeeba32aba5f560e9e43.zip", None),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 6):
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "imaging-portfolio-downloader"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(tmp, mode) as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(dest)
            return
        except Exception as e:  # network hiccups are common on large files: resume
            print(f"   attempt {attempt} failed ({e}); retrying ...")
            time.sleep(3 * attempt)
    raise RuntimeError(f"could not download {url}")


def main():
    DATA.mkdir(exist_ok=True)
    for name, url, digest in FILES:
        dest = DATA / name
        if dest.exists() and (digest is None or sha256(dest) == digest):
            print(f"ok       {name}")
            continue
        print(f"download {name} ...", flush=True)
        dest.unlink(missing_ok=True)
        download(url, dest)
        if digest and sha256(dest) != digest:
            raise RuntimeError(f"checksum mismatch for {name}: delete it and re-run")
        print(f"ok       {name}")

    bccd = DATA / "BCCD_Dataset-master"
    if not (bccd / "BCCD" / "JPEGImages").exists():
        with zipfile.ZipFile(DATA / "bccd.zip") as z:
            top = z.namelist()[0].split("/")[0]
            z.extractall(DATA)
        if top != bccd.name:
            shutil.move(str(DATA / top), str(bccd))
    n = len(list((bccd / "BCCD" / "JPEGImages").glob("*.jpg")))
    assert n == 364, f"expected 364 BCCD images, found {n}"
    print(f"ok       BCCD extracted ({n} images)\nAll data ready in {DATA}")


if __name__ == "__main__":
    main()
