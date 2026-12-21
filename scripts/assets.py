"""Fetch a pinned SDK archive or check a locally supplied reference assembly."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SDK = "wuji-sdk-c-2026.8.31-x86_64-linux-gnu.tar.gz"
URL = f"https://github.com/wuji-technology/wuji-sdk/releases/download/v2026.8.31/{SDK}"
SHA256 = "c7292de6377a266c8eb151560114dadb6f1fc3f1003c10a5ddffcf29879e3ba7"
SIZE = 10070670


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = directory / SDK
    if dest.exists():
        if digest(dest) != SHA256:
            raise SystemExit(f"Existing file has a different digest: {dest}")
        return dest
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("SDK size or SHA-256 mismatch")
    with dest.open("xb") as f:
        f.write(data)
    return dest


def verify(path, collision=False):
    info = json.loads((ROOT / "configs/assets.lock.json").read_text())
    targets = {path: info["urdf_sha256"]}
    for group in (["meshes", "collision"] if collision else ["meshes"]):
        for name, expected in info[group].items():
            targets[path.parent / name] = expected
    failures = [f for f, sha in targets.items() if not f.is_file() or digest(f) != sha]
    if failures:
        raise SystemExit(f"{len(failures)} missing or different files. First mismatch: {failures[0].name}")
    print(f"Verified {len(targets)} files against the reference assembly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    download = sub.add_parser("wuji-c")
    download.add_argument("--out", type=Path, default=ROOT / "assets/local")
    check = sub.add_parser("verify")
    check.add_argument("urdf", type=Path)
    check.add_argument("--collision", action="store_true")
    args = parser.parse_args()
    if args.action == "wuji-c":
        print(f"Verified {fetch(args.out)}")
    else:
        verify(args.urdf, args.collision)
