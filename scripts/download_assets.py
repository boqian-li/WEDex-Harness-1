"""Install pinned public resources into an ignored local directory."""
import argparse
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
import zipfile

if __package__:
    from .adapters import convert
    from .assets import ROOT, digest, fetch
else:
    from adapters import convert
    from assets import ROOT, digest, fetch

LOCK = json.loads((ROOT / "configs/downloads.lock.json").read_text())
LOCAL = ROOT / "assets/local"


def verify(directory, resource):
    for name, sha in LOCK[resource]["files"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError(f"Missing or modified {path}. Move the resource directory aside and retry.")


def get(url, path, limit):
    with urllib.request.urlopen(url, timeout=120) as response, path.open("xb") as out:
        while chunk := response.read(1024**2):
            if out.tell() + len(chunk) > limit:
                raise ValueError("Download exceeded size limit")
            out.write(chunk)


def unpack(archive, output, expected):
    # Read only explicitly listed regular files. Never restore archive paths or permissions.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name.partition("/")[2]
            if not member.isfile() or name not in expected:
                continue
            if member.size > 100 * 1024**2:
                raise ValueError(f"Unexpected size for {name}")
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, path.open("xb") as out:
                shutil.copyfileobj(src, out)


def install(resource, directory, archives=None):
    spec = LOCK[resource]
    dest = directory / resource
    if dest.is_symlink():
        raise ValueError(f"Unexpected symlink at {dest}")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            stage = Path(tmp) / resource
            stage.mkdir()
            repo, rev = spec.get("repo"), spec["revision"]
            if resource == "sam2":
                for filename in spec["files"]:
                    get(f"https://huggingface.co/{repo}/resolve/{rev}/{filename}", stage / filename, 512 * 1024**2)
            elif resource == "arms":
                archive = (archives or Path(tmp)) / "arms.zip"
                if archives is None:
                    get(spec["url"], archive, 128 * 1024**2)
                if not zipfile.is_zipfile(archive):
                    raise ValueError("Expected the Gento ZIP. See docs/assets.md for --archives.")
                with zipfile.ZipFile(archive) as z:
                    for entry in z.infolist():
                        name = Path(entry.filename).name
                        if name in spec["files"] and entry.file_size < 32 * 1024**2:
                            with z.open(entry) as src, (stage / name).open("xb") as dst:
                                shutil.copyfileobj(src, dst)
            else:
                archive = (archives or Path(tmp)) / f"{resource}.tar.gz"
                if archives is None:
                    get(f"https://codeload.github.com/{repo}/tar.gz/{rev}", archive, 512 * 1024**2)
                unpack(archive, stage, spec["files"])
            verify(stage, resource)
            stage.rename(dest)
    verify(dest, resource)
    print(f"Verified {resource} at {spec['revision']} ({len(spec['files'])} files)")


def verify_robot(directory):
    for group in ("arms", "hands", "adapters"):
        verify(directory / group, group)
    verify(directory, "robot")


def robot_assets(directory=LOCAL, archives=None):
    """Populate a local assembly without changing any previously installed files."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    source = ROOT / "robot"
    verify(source, "robot")
    for resource in ("arms", "hands"):
        install(resource, directory, archives)
    dest = directory / "adapters"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / "adapters"
            convert(directory / "hands", staged)
            verify(staged, "adapters")
            staged.rename(dest)
    if (directory / "mounts").is_symlink():
        raise ValueError("Unexpected symlink for mounts")
    for name in LOCK["robot"]["files"]:
        path = directory / name
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write((source / name).read_bytes())
    verify_robot(directory)
    return directory / "robot.urdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Directory with arms.zip and hands.tar.gz")
    parser.add_argument("--all", action="store_true", help="Also fetch SAM weights and the Wuji C SDK")
    parser.add_argument("--sam2", action="store_true", help="Also fetch SAM weights")
    args = parser.parse_args()
    print(robot_assets(LOCAL, args.archives))
    if args.sam2 or args.all:
        install("sam2", LOCAL)
    if args.all:
        print(fetch(LOCAL))


if __name__ == "__main__":
    main()
