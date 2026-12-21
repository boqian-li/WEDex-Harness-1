"""Run directory: everything needed to audit and replay an episode.

  <run>/provenance.json      repo commit/dirty, harness file hashes, config, model, backend, prompt hash
  <run>/system_prompt.txt    exactly what was sent as the system prompt
  <run>/tools.json           exactly the tool definitions sent
  <run>/model/<seq>_<kind>.json   every request (images replaced by sizes) and response
  <run>/frames/<decision>/   the images the model was shown at that decision + state text
  <run>/turns.jsonl          decision records plus separate entries for the opening scan, retries and errors
  <run>/context.jsonl        context events: segment starts (reason), memo versions
  <run>/result.json          outcome category, reasons, totals
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from we_harness import HARNESS_ROOT, REPO_ROOT, __version__

SECRET_KEYS = {
    "api_key", "x-api-key", "x-goog-api-key", "authorization", "proxy-authorization",
    "token", "access_token", "refresh_token", "id_token",
    "client_secret", "private_key", "cookie", "set-cookie",
    "http_proxy", "https_proxy", "base_url", "endpoint", "project_id", "account_id",
}


def _secret_key(key: str) -> bool:
    name = key.lower().replace("-", "_")
    return (key.lower() in SECRET_KEYS or "bearer_token" in name
            or name.endswith(("_api_key", "_secret_access_key", "_access_token", "_private_key")))


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("<redacted>" if _secret_key(k) else _scrub(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args: str) -> str:
    if not (REPO_ROOT / ".git").exists():
        return ""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


class Evidence:
    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "model").mkdir(parents=True, exist_ok=True)
        (self.root / "frames").mkdir(exist_ok=True)
        self.seq = 0

    def write_json(self, name: str, doc: Any) -> None:
        (self.root / name).write_text(json.dumps(_scrub(doc), indent=1, ensure_ascii=False, default=str))

    def append(self, name: str, row: dict[str, Any]) -> None:
        with (self.root / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(_scrub(row), ensure_ascii=False, default=str) + "\n")

    def model(self, kind: str, payload: dict[str, Any]) -> None:
        if kind == "request":
            self.seq += 1
        self.write_json(f"model/{self.seq:04d}_{kind}.json", {"t": time.time(), **payload})

    def frames(self, decision: int, images, state_text: str) -> None:
        d = self.root / "frames" / f"{decision:03d}"
        d.mkdir(parents=True, exist_ok=True)
        for img in images:
            (d / f"{img.camera}.jpg").write_bytes(img.jpeg)
        (d / "state.txt").write_text(state_text)

    def frames_extra(self, decision: int, name: str, data: bytes) -> None:
        d = self.root / "frames" / f"{decision:03d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(data)

    def provenance(self, config: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
        files = sorted(p for p in (HARNESS_ROOT / "we_harness").rglob("*.py"))
        files += sorted(p for p in (HARNESS_ROOT / "prompts").rglob("*") if p.is_file())
        common = sorted((REPO_ROOT / "we_robot").rglob("*.py")) + [REPO_ROOT / "we_robot/hands/wuji2_postures.json"]
        doc = {
            "schema": "we_harness.run.v0", "harness_version": __version__, "started": time.time(),
            "repository": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                           "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))},
            "harness_files": {str(p.relative_to(REPO_ROOT)): sha(p) for p in files},
            "common_layer_files": {str(p.relative_to(REPO_ROOT)): sha(p) for p in common},
            "config": config, **extra,
        }
        self.write_json("provenance.json", doc)
        return doc
