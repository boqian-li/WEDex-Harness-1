"""Run metrics (docs/metrics.md): efficiency, cost and self-reported done, computed from a run's evidence only.

  .venv/bin/python -m we_harness.metrics <run_dir> [...]            # write <run_dir>/metrics.json (re-runnable)
  .venv/bin/python -m we_harness.metrics --print <run_dir>          # compute and print, write nothing
  .venv/bin/python -m we_harness.metrics --md t.md --pivot-csv p.csv --csv runs.csv \
        <run_dir | directory of runs> [...]     # results table (task x model), per-run table

The scorer reads run evidence and human labels. It updates metrics.json on each run and creates
label.json only if needed. Human judgments and model self-reports are recorded separately.

Scoring is offline. Prices come from configs/prices.json. Check cost.status for missing prices.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "we_harness.metrics.v2"
LABEL_SCHEMA = "we_harness.label.v1"
DEFAULT_PRICES = Path(__file__).resolve().parents[1] / "configs/prices.json"

#: Outcomes of loop.py (EpisodeResult.outcome) plus `incomplete`: the process ended without writing result.json.
OUTCOMES = ("model_done", "gave_up", "over_budget", "safety_stop", "behaviour_failure", "operator_stop",
            "infra_failure", "incomplete")
#: Outcomes that say nothing about the model (docs/metrics.md): left out of every rate's denominator.
NOT_COUNTED = ("infra_failure", "incomplete")
#: What the model itself reported about the task (docs/metrics.md): exactly three values, by how the episode ended.
#: Every other ending is technical (the model was cut off or the harness failed): "not_applicable", outcome kept.
SELF_REPORT = {"model_done": "success", "gave_up": "failure", "over_budget": "none_at_limit"}
SELF_REPORTS = ("success", "failure", "none_at_limit")

LABEL_TEMPLATE: dict[str, Any] = {
    "schema": LABEL_SCHEMA,
    "_how": "Filled by the judge (docs/metrics.md). success: true/false. steps: [{\"name\": ..., \"success\": true/false}] "
            "in the task's own step list, or steps_succeeded + steps_total. valid: false takes the run out of the rates "
            "(say why in invalid_reason). Unknown stays null.",
    "task_id": None, "category": None,
    "valid": None, "invalid_reason": None,
    "success": None,
    "steps": [], "steps_succeeded": None, "steps_total": None,
    # A scoring override changes the self-report category while preserving the recorded outcome.
    "self_report_override": None, "self_report_override_reason": None,
    # Group a run under the corrected task text. Provenance retains the prompt sent to the model.
    "task_text": None,
    "interventions": None,        # how many times a person stepped in (why: in note)
    "judged_by": None, "judged_at": None, "note": "",
}


# ── reading evidence ───────────────────────────────────────────────────────

def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _jsonl(path: Path, warnings: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1          # e.g. the last line of a killed process
            continue
        if isinstance(row, dict):
            rows.append(row)
    if bad:
        warnings.append(f"{path.name}: {bad} unreadable line(s) skipped")
    return rows


_T_HEAD = re.compile(r'^\s*\{\s*"t":\s*([0-9.eE+]+)')


def _request_time(path: Path) -> float | None:
    """The `t` a request file starts with (evidence.py writes it first), without parsing a large body."""
    try:
        with path.open("r", encoding="utf-8") as f:
            m = _T_HEAD.match(f.read(200))
        if m:
            return float(m.group(1))
    except (OSError, ValueError):
        return None
    doc = _load(path)
    return float(doc["t"]) if isinstance(doc, dict) and isinstance(doc.get("t"), (int, float)) else None


def _int(x: Any) -> int:
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def _zero_tokens() -> dict[str, Any]:
    return {"input_total": 0, "input_uncached": 0, "cache_read": 0, "cache_write": 0, "cache_write_by_ttl": {},
            "output": 0, "reasoning": 0}


def tokens_from_response(body: dict[str, Any], provider: str) -> dict[str, Any] | None:
    """One response's usage as the billed, disjoint classes (docs/metrics.md), from the provider's own usage object.
    `reasoning` is part of `output`. None when the body carries no usage."""
    if isinstance(body, dict) and isinstance(body.get("usageMetadata"), dict):
        # Gemini generateContent: promptTokenCount is every input token (cached ones included); thinking tokens are
        # billed as output; implicit caching has no write charge
        um, tk = body["usageMetadata"], _zero_tokens()
        tk["cache_read"] = _int(um.get("cachedContentTokenCount"))
        tk["input_uncached"] = _int(um.get("promptTokenCount")) - tk["cache_read"]
        tk["reasoning"] = _int(um.get("thoughtsTokenCount"))
        tk["output"] = _int(um.get("candidatesTokenCount")) + tk["reasoning"]
        tk["input_total"] = tk["input_uncached"] + tk["cache_read"]
        tk["service_tier"] = um.get("trafficType")
        return tk
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return None
    tk = _zero_tokens()
    anthropic = provider == "anthropic_messages" or (provider != "openai_responses" and (
        "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage or body.get("type") == "message"))
    if anthropic:
        # Messages API: input_tokens leaves out the cache reads and writes
        tk["input_uncached"] = _int(usage.get("input_tokens"))
        tk["cache_read"] = _int(usage.get("cache_read_input_tokens"))
        tk["cache_write"] = _int(usage.get("cache_creation_input_tokens"))
        by = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
        ttl = {"5m": _int(by.get("ephemeral_5m_input_tokens")), "1h": _int(by.get("ephemeral_1h_input_tokens"))}
        if sum(ttl.values()) != tk["cache_write"]:      # no (or an inconsistent) breakdown: the default lifetime
            ttl = {"default": tk["cache_write"]}
        tk["cache_write_by_ttl"] = {k: v for k, v in ttl.items() if v}
        tk["output"] = _int(usage.get("output_tokens"))
        tk["reasoning"] = _int((usage.get("output_tokens_details") or {}).get("thinking_tokens"))
        tk["service_tier"] = usage.get("service_tier")
    else:
        # Responses API: input_tokens is every input token; cached_tokens and cache_write_tokens are disjoint parts
        det = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        total = _int(usage.get("input_tokens"))
        tk["cache_read"] = _int(det.get("cached_tokens"))
        tk["cache_write"] = _int(det.get("cache_write_tokens"))
        tk["input_uncached"] = total - tk["cache_read"] - tk["cache_write"]
        ttl_name = (body.get("prompt_cache_options") or {}).get("ttl") if isinstance(body.get("prompt_cache_options"), dict) else None
        if tk["cache_write"]:
            # the split by lifetime when the response gives one that adds up (30 minutes and 12 hours are priced
            # differently); else the lifetime the request named, else the default one
            wd = det.get("cache_write_tokens_details") if isinstance(det.get("cache_write_tokens_details"), dict) else {}
            split = {"30m": _int(wd.get("ttl_30m_tokens")), "12h": _int(wd.get("ttl_12h_tokens"))}
            tk["cache_write_by_ttl"] = ({k: v for k, v in split.items() if v} if sum(split.values()) == tk["cache_write"]
                                        else {ttl_name or "default": tk["cache_write"]})
        tk["output"] = _int(usage.get("output_tokens"))
        tk["reasoning"] = _int((usage.get("output_tokens_details") or {}).get("reasoning_tokens"))
        tk["service_tier"] = body.get("service_tier")
    tk["input_total"] = tk["input_uncached"] + tk["cache_read"] + tk["cache_write"]
    return tk


def tokens_from_turn(usage: dict[str, Any], provider: str) -> dict[str, Any] | None:
    """Fallback when a response file is missing: the adapter's normalised usage in turns.jsonl."""
    if not isinstance(usage, dict) or not usage:
        return None
    tk = _zero_tokens()
    tk["cache_read"] = _int(usage.get("cache_read_input_tokens", usage.get("cached_input_tokens")))
    tk["cache_write"] = _int(usage.get("cache_creation_input_tokens"))
    if provider == "anthropic_messages":
        tk["input_uncached"] = _int(usage.get("input_tokens"))
    else:   # OpenAI Responses includes cached tokens in input_tokens.
        tk["input_uncached"] = _int(usage.get("input_tokens")) - tk["cache_read"] - tk["cache_write"]
    if tk["cache_write"]:
        tk["cache_write_by_ttl"] = {"default": tk["cache_write"]}
    tk["output"] = _int(usage.get("output_tokens"))
    tk["reasoning"] = _int(usage.get("thinking_tokens", usage.get("reasoning_output_tokens")))
    tk["input_total"] = tk["input_uncached"] + tk["cache_read"] + tk["cache_write"]
    tk["service_tier"] = None
    return tk


def read_calls(run_dir: Path, provider: str, turn_rows: list[dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
    """Match API requests to response files in sequence order."""
    mdir = run_dir / "model"
    seqs = sorted(int(p.name[:4]) for p in mdir.glob("[0-9][0-9][0-9][0-9]_request.json")) if mdir.is_dir() else []
    calls: list[dict[str, Any]] = []
    for seq in seqs:
        c: dict[str, Any] = {"seq": seq, "t_request": _request_time(mdir / f"{seq:04d}_request.json"), "answered": False,
                             "t_response": None, "latency_s": None, "decision": None, "tokens": None, "tokens_source": None,
                             "model_version": None, "stop_reason": None}
        resp = _load(mdir / f"{seq:04d}_response.json")
        if isinstance(resp, dict):
            body = resp.get("body") if isinstance(resp.get("body"), dict) else {}
            c["answered"] = True
            c["t_response"] = float(resp["t"]) if isinstance(resp.get("t"), (int, float)) else None
            if isinstance(resp.get("latency_s"), (int, float)):
                c["latency_s"] = float(resp["latency_s"])
            c["tokens"] = tokens_from_response(body, provider)
            c["tokens_source"] = "response" if c["tokens"] else None
            c["model_version"] = body.get("model", body.get("modelVersion"))
            cand = (body.get("candidates") or [{}])[0] if isinstance(body.get("candidates"), list) else {}
            c["stop_reason"] = body.get("stop_reason", body.get("status", cand.get("finishReason") if isinstance(cand, dict) else None))
        calls.append(c)
    # which decision a call belongs to: the k-th answered call is the k-th decided turn (a decision row or a row whose
    # tool calls raised); an unanswered call belongs to the decision the next answered call decided
    decided = [r for r in turn_rows if "segment" in r or ("calls" in r and "error" in r and "retry" not in r)]
    answered = [c for c in calls if c["answered"]]
    if len(answered) < len(decided) and calls:
        warnings.append(f"{len(decided)} decided turns in turns.jsonl but {len(answered)} answered requests in model/")
    for c, row in zip(answered, decided):
        c["decision"] = row.get("decision")
        if c["tokens"] is None and isinstance(row.get("usage"), dict):
            c["tokens"], c["tokens_source"] = tokens_from_turn(row["usage"], provider), "turns.jsonl"
        if c["latency_s"] is None and isinstance(row.get("latency_s"), (int, float)):
            c["latency_s"] = float(row["latency_s"])
        elif isinstance(row.get("latency_s"), (int, float)) and abs(c["latency_s"] - row["latency_s"]) > 0.02:
            warnings.append(f"request {c['seq']:04d}: latency {c['latency_s']:.2f} s in model/ but {row['latency_s']} s in turns.jsonl")
    nxt = None
    for c in reversed(calls):
        if c["answered"]:
            nxt = c["decision"]
        elif nxt is not None:
            c["decision"] = nxt
    if not calls and decided:        # no model/ directory (evidence trimmed): the decided turns are all that is known
        warnings.append("no model/ request files: LLM calls, tokens and latency come from turns.jsonl only")
        for i, row in enumerate(decided, 1):
            tk = tokens_from_turn(row.get("usage") or {}, provider)
            calls.append({"seq": i, "t_request": None, "t_response": None, "answered": True, "decision": row.get("decision"),
                          "latency_s": float(row["latency_s"]) if isinstance(row.get("latency_s"), (int, float)) else None,
                          "tokens": tk, "tokens_source": "turns.jsonl" if tk else None,
                          "model_version": row.get("model_version"), "stop_reason": row.get("stop_reason")})
    return calls


# ── prices ─────────────────────────────────────────────────────────────────

def load_prices(path: Path | None = None) -> dict[str, Any]:
    path = Path(path or DEFAULT_PRICES)
    raw = path.read_bytes()
    doc = json.loads(raw)
    doc["_path"], doc["_sha256"] = str(path), hashlib.sha256(raw).hexdigest()
    return doc


def platform_of(provider: dict[str, Any]) -> str:
    """The billing platform of a run, from provenance.provider."""
    name = provider.get("provider")
    if name == "anthropic_messages":
        return str(provider.get("platform") or "anthropic")
    if name == "openai_responses":
        return "openai" if provider.get("path", "api") == "api" else "openai-custom"
    if name == "gemini" or str(name).startswith("gemini_"):
        platform = provider.get("platform")
        return "gemini" if not platform or platform == "gemini_api" else str(platform)
    return str(name or "unknown")


def find_price(prices: dict[str, Any], platform: str, model: str | None, region: str | None = None,
               basis: str = "vendor_list") -> tuple[dict | None, str]:
    """(entry, note) among the entries of one basis: "vendor_list" = the model vendor's public list price, whatever
    platform served the run; "platform" = what that platform and region publish. An entry matches on platform and
    model id as sent; one that names regions matches only those."""
    for e in prices.get("entries", []):
        if e.get("basis", "vendor_list") == basis and platform in (e.get("platforms") or []) and model in (e.get("models") or []):
            if e.get("regions") and region not in e["regions"]:
                return e, f"price checked for {e['regions']}, the run used region {region}"
            return e, ""
    return None, f"no `{basis}` price entry for platform `{platform}`, model `{model}`"


def price_call(tk: dict[str, Any], entry: dict[str, Any]) -> tuple[dict[str, float] | None, str]:
    """(USD by token class, problem) for one answered call. Prices are USD per 1,000,000 tokens."""
    p = entry
    lc = entry.get("long_context")
    if isinstance(lc, dict) and tk["input_total"] > lc.get("above_input_tokens", float("inf")):
        p = lc            # the whole request is billed at the long-context prices
    writes = p.get("cache_write") or {}
    usd = {"input_uncached": tk["input_uncached"] * p["input"] / 1e6, "cache_read": tk["cache_read"] * p["cache_read"] / 1e6,
           "output": tk["output"] * p["output"] / 1e6, "cache_write": 0.0}
    for ttl, n in (tk.get("cache_write_by_ttl") or {}).items():
        key = entry.get("cache_write_default_ttl") if ttl == "default" else ttl
        if key not in writes:
            return None, f"no cache-write price for lifetime `{ttl}`"
        usd["cache_write"] += n * writes[key] / 1e6
    tier = tk.get("service_tier")
    if tier is not None and entry.get("service_tiers") and tier not in entry["service_tiers"]:
        return usd, f"service tier `{tier}` is not the priced one {entry['service_tiers']}"
    return usd, ""


# ── statistics ─────────────────────────────────────────────────────────────

def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (the common default, numpy's `linear`)."""
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def latency_stats(calls: list[dict[str, Any]]) -> dict[str, Any]:
    v = [c["latency_s"] for c in calls if c["answered"] and c["latency_s"] is not None]
    if not v:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None, "sum": 0.0}
    return {"n": len(v), "mean": round(statistics.fmean(v), 3), "median": round(statistics.median(v), 3),
            "p90": round(percentile(v, 90), 3), "min": round(min(v), 3), "max": round(max(v), 3), "sum": round(sum(v), 3)}


def token_totals(calls: list[dict[str, Any]]) -> dict[str, Any]:
    tot = _zero_tokens()
    n = 0
    for c in calls:
        tk = c.get("tokens")
        if not (c["answered"] and tk):
            continue
        n += 1
        for k in ("input_total", "input_uncached", "cache_read", "cache_write", "output", "reasoning"):
            tot[k] += tk[k]
        for ttl, v in (tk.get("cache_write_by_ttl") or {}).items():
            tot["cache_write_by_ttl"][ttl] = tot["cache_write_by_ttl"].get(ttl, 0) + v
    tot["calls_with_usage"] = n
    tot["per_call_mean"] = ({k: round(tot[k] / n, 1) for k in ("input_total", "cache_read", "cache_write", "output", "reasoning")}
                            if n else None)
    tot["cache_read_share"] = round(tot["cache_read"] / tot["input_total"], 4) if tot["input_total"] else None
    return tot


BASIS_NOTES = {
    "vendor_list": "the model vendor's public list price (standard tier), whatever platform served the run; the actual "
                   "bill can differ by platform and region (cost.usd_platform_rate, where that rate is in the price table)",
    "platform": "the price the serving platform publishes for the run's region",
}


def _price_calls(calls: list[dict[str, Any]], entry: dict[str, Any]) -> tuple[dict[str, float], list[float | None], set[str], int]:
    """(USD by token class, USD per call aligned with "calls", problems, answered calls that could not be priced)."""
    breakdown = {"input_uncached": 0.0, "cache_read": 0.0, "cache_write": 0.0, "output": 0.0}
    per: list[float | None] = []
    problems: set[str] = set()
    unpriced = 0
    for c in calls:
        per.append(None)
        if not c["answered"]:
            continue
        usd, problem = price_call(c["tokens"], entry) if c.get("tokens") else (None, "")
        if problem:
            problems.add(problem)
        if usd is None:
            unpriced += 1
            continue
        per[-1] = round(sum(usd.values()), 6)
        for k, v in usd.items():
            breakdown[k] += v
    return breakdown, per, problems, unpriced


def cost_of(calls: list[dict[str, Any]], prices: dict[str, Any] | None, provider: dict[str, Any]) -> dict[str, Any]:
    """Price every answered call on the table's default basis; set each call's "cost_usd". docs/metrics.md"""
    prices = prices or {}
    platform, model, basis = platform_of(provider), provider.get("model"), prices.get("default_basis", "vendor_list")
    out: dict[str, Any] = {"usd": None, "status": "no_price", "currency": "USD", "price_basis": basis,
                           "price_basis_note": BASIS_NOTES.get(basis, ""), "platform": platform, "model": model,
                           "price_id": None, "price_verified": None, "price_date_checked": None, "price_sources": [],
                           "prices_file_sha256": prices.get("_sha256"), "breakdown_usd": None,
                           "usd_platform_rate": None, "platform_price_id": None, "notes": []}
    for c in calls:
        c["cost_usd"] = None
    if provider.get("provider") == "scripted" or provider.get("path") == "none":
        out["status"] = "not_applicable"
        out["notes"].append("Scripted runs have no API charges.")
        return out
    if basis != "platform":      # for information: the same tokens at the serving platform's own rate
        pe, pnote = find_price(prices, platform, model, provider.get("region"), "platform")
        if pe is not None and not pnote:
            bd, _, pproblems, punpriced = _price_calls(calls, pe)
            if not punpriced and not pproblems:
                out["usd_platform_rate"], out["platform_price_id"] = round(sum(bd.values()), 6), pe.get("id")
    entry, note = find_price(prices, platform, model, provider.get("region"), basis)
    # Older records can use a deployment alias. Preserve exact matches in user price
    # tables and use the vendor list only for a known model from the same API family.
    if entry is None and basis == "vendor_list" and model:
        family = str(provider.get("provider", ""))
        vendor = None
        if family == "anthropic_messages":
            vendor = "anthropic"
        elif family == "gemini" or family.startswith("gemini_"):
            vendor = "gemini"
        if vendor:
            canonical = model.rsplit(".", 1)[-1] if vendor == "anthropic" else model
            match, warning = find_price(prices, vendor, canonical, provider.get("region"), basis)
            if match is not None:
                entry, note = match, warning
    if entry is None:
        out["notes"].append(note)
        return out
    out.update(price_id=entry.get("id"), price_verified=bool(entry.get("verified")),
               price_date_checked=entry.get("date_checked"), price_sources=entry.get("sources") or [])
    if note:
        out["notes"].append(note)
    breakdown, per, problems, unpriced = _price_calls(calls, entry)
    for c, usd in zip(calls, per):
        c["cost_usd"] = usd
    out["breakdown_usd"] = {k: round(v, 6) for k, v in breakdown.items()}
    out["usd"] = round(sum(breakdown.values()), 6)
    out["notes"] += sorted(problems)
    if unpriced:
        out["notes"].append(f"{unpriced} answered call(s) could not be priced (no usage or no price for a token class): the total leaves them out")
        out["status"] = "partial"
    elif problems or note or not entry.get("verified"):
        out["status"] = "unverified_price"
        if not entry.get("verified"):
            out["notes"].append(f"price entry `{entry.get('id')}` is marked unverified: {entry.get('note', '')}".strip())
    else:
        out["status"] = "ok"
    return out


# ── one run ────────────────────────────────────────────────────────────────

def _refused_before_moving(row: dict[str, Any]) -> bool:
    """A trace row of a moving tool call that did not move the robot: not ok and no motion window."""
    return row.get("ok") is False and not row.get("motion")


def _trace_times(trace: list[dict[str, Any]]) -> dict[str, float] | None:
    """Seconds by kind of work, from trace.jsonl (None for runs recorded before it existed)."""
    if not trace:
        return None
    t = {"model": 0.0, "model_failed_attempts": 0.0, "retry_wait": 0.0, "tools": 0.0, "tools_moving": 0.0,
         "tools_non_moving": 0.0, "robot_motion": 0.0, "observe": 0.0}
    failed_end: dict[Any, float] = {}
    for r in trace:
        try:
            dur = max(0.0, float(r["t_end"]) - float(r["t_start"]))
        except (KeyError, TypeError, ValueError):
            continue
        kind = r.get("kind")
        if kind == "model":
            d = r.get("decision")
            if d in failed_end:       # the pause between a failed attempt and the next one for the same decision
                t["retry_wait"] += max(0.0, float(r["t_start"]) - failed_end.pop(d))
            if "error" in r:
                t["model_failed_attempts"] += dur
                failed_end[d] = float(r["t_end"])
            elif "abandoned" in r:    # the request still on its way at the time limit: no reply was used
                t["model_failed_attempts"] += dur
            else:
                t["model"] += dur
        elif kind == "tool":
            t["tools"] += dur
            t["tools_moving" if r.get("moving") else "tools_non_moving"] += dur
            for w in r.get("motion") or []:
                if isinstance(w, (list, tuple)) and len(w) == 2:
                    t["robot_motion"] += max(0.0, float(w[1]) - float(w[0]))
        elif kind == "observe":
            t["observe"] += dur
    return t


def _label_path(run_dir: Path) -> Path:
    current = run_dir / "label.json"
    legacy = run_dir / "owner_label.json"
    return legacy if not current.exists() and legacy.is_file() else current


def read_label(run_dir: Path) -> dict[str, Any]:
    doc = _load(_label_path(Path(run_dir)))
    label = {k: v for k, v in LABEL_TEMPLATE.items() if not k.startswith("_")}
    if isinstance(doc, dict):
        label.update({k: doc[k] for k in label if k in doc and k != "schema"})
    return label


def judgment_block(label: dict[str, Any]) -> dict[str, Any]:
    """Calculate step completion from human labels, independently of the model's self-report."""
    out = dict(label)
    # A step list must be fully labelled to yield a rate. Use aggregate counts only if no list is present.
    listed = [s for s in (label.get("steps") or []) if isinstance(s, dict)]
    if listed:
        judged = all(isinstance(s.get("success"), bool) for s in listed)
        out["steps_total"] = len(listed) if judged else None
        out["steps_succeeded"] = sum(1 for s in listed if s["success"]) if judged else None
    n, k = out.get("steps_total"), out.get("steps_succeeded")
    ok = isinstance(n, int) and isinstance(k, int) and n > 0 and 0 <= k <= n
    out["per_step_success_rate"] = round(k / n, 4) if ok else None
    return out


class UnscoredRun(ValueError):
    """A run that does not qualify for scoring."""


def _resume_progress(run_id: str, resumed: dict[str, Any] | None, budget: dict[str, Any]) -> tuple[int, float]:
    """Check the budget at the start of a recovered segment. A trial may end at its limit."""
    if resumed is None:
        return 0, 0.0
    first = resumed.get("first_decision")
    elapsed = resumed.get("elapsed_s_carried")
    parent = resumed.get("from_run")
    if (not isinstance(parent, str) or not parent or parent == run_id
            or resumed.get("from_outcome") != "infra_failure" or resumed.get("scored") is False):
        raise UnscoredRun(f"{run_id} requires a scored recovery from an infrastructure failure")
    if (type(first) is not int or first < 1 or type(elapsed) not in (int, float)
            or not math.isfinite(elapsed) or elapsed < 0):
        raise UnscoredRun(f"{run_id} has invalid recovery counters")
    minutes, decisions = budget.get("max_minutes"), budget.get("max_decisions")
    if (type(minutes) not in (int, float) or not math.isfinite(minutes) or minutes <= 0
            or (decisions is not None and (type(decisions) is not int or decisions < 1))):
        raise UnscoredRun(f"{run_id} has no valid trial budget")
    if elapsed >= 60 * minutes:
        raise UnscoredRun(f"{run_id} has no time remaining")
    if decisions is not None and first > decisions:
        raise UnscoredRun(f"{run_id} has no decisions remaining")
    return first - 1, float(elapsed)


def compute(run_dir: Path, prices: dict[str, Any] | None = None) -> dict[str, Any]:
    """The metrics of one run directory, from its evidence alone."""
    run_dir = Path(run_dir)
    warnings: list[str] = []
    prov = _load(run_dir / "provenance.json") or {}
    result = _load(run_dir / "result.json")
    if not prov:
        warnings.append("provenance.json missing or unreadable")
    provider = prov.get("provider") if isinstance(prov.get("provider"), dict) else {}
    cfg = prov.get("config") if isinstance(prov.get("config"), dict) else {}
    harness = cfg.get("harness") if isinstance(cfg.get("harness"), dict) else {}
    resumed = prov.get("resumed")
    if resumed is not None and not isinstance(resumed, dict):
        raise UnscoredRun(f"{run_dir.name} has invalid recovery metadata")
    budget = harness.get("budget") if isinstance(harness.get("budget"), dict) else {}
    carried_dec, carried_s = _resume_progress(run_dir.name, resumed, budget)
    turns = _jsonl(run_dir / "turns.jsonl", warnings)
    trace = _jsonl(run_dir / "trace.jsonl", warnings)
    context = _jsonl(run_dir / "context.jsonl", warnings)
    calls = read_calls(run_dir, provider.get("provider", ""), turns, warnings)

    # decisions: every answered model turn the loop took as a decision (budget counts all of them)
    rows = [r for r in turns if "segment" in r]
    errored = [r for r in turns if "calls" in r and "error" in r and "retry" not in r and "segment" not in r]
    invalid = [r for r in rows if r.get("invalid")]
    n_dec = len(rows) + len(errored)
    results = [x for r in rows if not r.get("invalid") for x in (r.get("results") or []) if isinstance(x, dict)]
    not_run = sum(1 for x in results if isinstance(x.get("report"), dict) and "not_executed" in x["report"])
    tool_rows = [r for r in trace if r.get("kind") == "tool" and not r.get("auto")]

    # how the run ended
    if isinstance(result, dict) and result.get("outcome"):
        outcome, reason = str(result["outcome"]), str(result.get("reason") or "")
    else:
        outcome, reason = "incomplete", "no result.json: the process ended without closing the episode"
        warnings.append(reason)
    done = outcome == "model_done"
    budget_hit = None
    if outcome == "over_budget":
        budget_hit = "decisions" if "decisions used" in reason else "minutes" if "minutes used" in reason else "unknown"
    claim = result.get("claim") if isinstance(result, dict) else None
    if isinstance(result, dict) and isinstance(result.get("decisions"), int) and result["decisions"] - carried_dec != n_dec:
        warnings.append(f"result.json says {result['decisions']} decisions ({carried_dec} carried from the resumed run); "
                        f"turns.jsonl holds {n_dec} decided turns for this run")
    label = read_label(run_dir)
    preflight_stop = outcome == "operator_stop" and "(preflight)" in reason
    self_report = SELF_REPORT.get(outcome, "not_applicable") if prov.get("mode", "run") == "run" else "not_applicable"
    self_report_computed, override = self_report, label.get("self_report_override")
    if override is not None:
        if override in SELF_REPORTS + ("not_applicable",):
            self_report = override
        else:
            warnings.append(f"label self_report_override {override!r} is not one of {SELF_REPORTS + ('not_applicable',)}; ignored")
    # a run with a self-report (success / failure / none_at_limit, possibly set by the judge's
    # self_report_override) counts; a not_applicable ending (safety / operator stop, cut-off replies) does not count
    # unless the judge marks it valid: true (default: rerun it)
    counts = (outcome not in NOT_COUNTED and prov.get("mode", "run") == "run" and not preflight_stop
              and label.get("valid") is not False and n_dec > 0       # no decision at all: the model never acted
              and (self_report in SELF_REPORTS or label.get("valid") is True))

    # time
    stamps = [float(r[k]) for r in trace for k in ("t_start", "t_end") if isinstance(r.get(k), (int, float))]
    stamps += [c[k] for c in calls for k in ("t_request", "t_response") if c.get(k)]
    started = prov.get("started") if isinstance(prov.get("started"), (int, float)) else None
    if isinstance(result, dict) and isinstance(result.get("elapsed_s"), (int, float)):
        wall, time_source = round(float(result["elapsed_s"]) - carried_s, 1), "result.json elapsed_s"
    elif started is not None and stamps:
        wall, time_source = round(max(0.0, max(stamps) - started), 1), "last evidence timestamp - provenance.started"
        warnings.append("wall time estimated from evidence timestamps (no elapsed_s)")
    else:
        wall, time_source = None, "unknown"
    lat = latency_stats(calls)
    parts = _trace_times(trace)
    if parts is None:
        parts = {"model": lat["sum"], "model_failed_attempts": None, "retry_wait": None, "tools": None, "tools_moving": None,
                 "tools_non_moving": None, "robot_motion": None, "observe": None, "other": None}
        breakdown_source = "model = sum of latencies; no trace.jsonl for the rest"
    else:
        known = sum(parts[k] for k in ("model", "model_failed_attempts", "retry_wait", "tools", "observe"))
        parts["other"] = round(wall - known, 3) if wall is not None else None
        breakdown_source = "trace.jsonl"
    parts = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in parts.items()}

    answered = [c for c in calls if c["answered"]]
    retries = sum(1 for r in turns if "retry" in r)
    cont = sum(1 for e in context if e.get("event") == "segment" and str(e.get("reason", "")).startswith("continuation_error"))
    if not context and isinstance(result, dict):
        cont = _int(result.get("restarts"))
    unanswered = len(calls) - len(answered)
    segs = [e for e in context if e.get("event") == "segment"]
    n_segments = len(segs) if segs else (len({r.get("segment") for r in rows}) or None)

    tokens = token_totals(calls)
    cost = cost_of(calls, prices, provider)
    cost["usd_per_decision"] = round(cost["usd"] / n_dec, 6) if cost["usd"] is not None and n_dec else None
    versions = sorted({c["model_version"] for c in answered if c.get("model_version")})
    repo = prov.get("repository") if isinstance(prov.get("repository"), dict) else {}

    return {
        "schema": SCHEMA, "definitions": "docs/metrics.md", "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run": {
            "run_id": run_dir.name, "task": label.get("task_text") or prov.get("task"), "task_as_run": prov.get("task"), "label": prov.get("label"), "mode": prov.get("mode"),
            # Use the task assigned by the judge when available.
            "task_id": label.get("task_id") or prov.get("task_id"), "category": label.get("category") or prov.get("category"),
            "repeat": prov.get("repeat"),
            "harness_version": prov.get("harness_version"), "commit": repo.get("commit"), "dirty": repo.get("dirty"),
            "config": cfg.get("_path"), "harness_config": cfg.get("_harness_file"), "system_prompt": harness.get("system_prompt"),
            "exclude_tools": harness.get("exclude_tools") or [],
            "ablation": harness.get("ablation"),      # a registered ablation, or null = main harness
            "provider": provider.get("provider"), "platform": platform_of(provider) if provider else None,
            "path": provider.get("path"), "model": provider.get("model"), "model_versions": versions,
            "effort": provider.get("effort"), "backend": (prov.get("backend") or {}).get("backend") if isinstance(prov.get("backend"), dict) else None,
            "started": started, "started_local": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)) if started else None,
            "budget": {"max_decisions": budget.get("max_decisions"), "max_minutes": budget.get("max_minutes")},
            "resumed_from": resumed.get("from_run") if resumed else None,
            "decisions_carried": carried_dec, "elapsed_s_carried": carried_s,
        },
        "end": {
            "outcome": outcome, "reason": reason[:500], "result_present": isinstance(result, dict),
            # what the model reported: success (done) | failure (give_up) | none_at_limit (a limit reached) | not_applicable
            "self_report": self_report, "limit_reached": budget_hit,
            "self_report_computed": self_report_computed,
            "self_report_overridden_by_judge": self_report != self_report_computed,
            "self_report_override_reason": label.get("self_report_override_reason") if self_report != self_report_computed else None,
            "limits": {"max_decisions": budget.get("max_decisions"), "max_minutes": budget.get("max_minutes")},
            "self_reported_done": done, "done_claim": claim if done else None,
            "gave_up": outcome == "gave_up", "give_up_reason": claim if outcome == "gave_up" else None,
            "budget_exhausted": budget_hit, "counts_for_rates": counts,
            "done_calls": sum(1 for r in rows for c in (r.get("calls") or []) if isinstance(c, dict) and c.get("name") == "done"),
        },
        "efficiency": {
            "wall_time_s": wall, "time_source": time_source,
            "time_breakdown_s": parts, "time_breakdown_source": breakdown_source,
            "llm_calls": len(calls), "llm_calls_answered": len(answered), "llm_calls_unanswered": unanswered,
            "unanswered_retried": min(retries, unanswered), "unanswered_continuation_error": min(cont, max(0, unanswered - retries)),
            "unanswered_other": max(0, unanswered - retries - cont),
            "latency_s": lat,
            "decisions": n_dec, "decisions_valid": len(rows) - len(invalid), "decisions_invalid": len(invalid),
            "decisions_errored": len(errored),
            "tool_calls": sum(len(r.get("calls") or []) for r in rows) + sum(len(r.get("calls") or []) for r in errored),
            "tool_calls_executed": len(results) - not_run,
            "tool_calls_not_ok": sum(1 for x in results if x.get("ok") is False and not (isinstance(x.get("report"), dict) and "not_executed" in x["report"])),
            # Count only motions that started. Track refusals before motion separately.
            "actions_moving": sum(1 for r in tool_rows if r.get("moving") and not _refused_before_moving(r)) if trace else None,
            "actions_moving_refused": sum(1 for r in tool_rows if r.get("moving") and _refused_before_moving(r)) if trace else None,
            "segments": n_segments, "continuation_restarts": cont,
            "seconds_per_decision": round(wall / n_dec, 2) if wall is not None and n_dec else None,
        },
        "tokens": tokens,
        "cost": cost,
        "judgment": judgment_block(label),
        "calls": [{"seq": c["seq"], "decision": c["decision"], "answered": c["answered"], "t_request": c["t_request"],
                   "latency_s": round(c["latency_s"], 3) if c["latency_s"] is not None else None,
                   "tokens": {k: v for k, v in c["tokens"].items() if k != "service_tier"} if c.get("tokens") else None,
                   "tokens_source": c.get("tokens_source"), "cost_usd": c.get("cost_usd"), "stop_reason": c.get("stop_reason")}
                  for c in calls],
        "warnings": warnings,
    }


def write_metrics(run_dir: Path, prices_path: Path | None = None) -> dict[str, Any]:
    """Compute and write <run_dir>/metrics.json; create the judge's label file once (never overwritten)."""
    run_dir = Path(run_dir)
    m = compute(run_dir, load_prices(prices_path))
    label = _label_path(run_dir)
    if not label.exists():
        with label.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(LABEL_TEMPLATE, indent=1, ensure_ascii=False) + "\n")
    tmp = run_dir / "metrics.json.tmp"
    tmp.write_text(json.dumps(m, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(run_dir / "metrics.json")
    return m


# ── many runs ──────────────────────────────────────────────────────────────

def merge_resumed(ms: list[dict[str, Any]], prices: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Combine runs resumed after an infrastructure failure. Counts, times,
    tokens and cost are summed, latency statistics are recomputed over all calls, the ending and the judge's label
    are the last run's. Runs whose predecessor is not in the list stay as they are."""
    by_id = {m["run"]["run_id"]: m for m in ms}
    single = dict(by_id)        # every run on its own: a chain is built from these, never from an earlier merge
    absorbed: set[str] = set()  # Avoid counting intermediate segments twice in longer chains.
    out: list[dict[str, Any]] = []
    for m in ms:
        chain = [m]
        seen = {m["run"]["run_id"]}
        while chain[0]["run"].get("resumed_from") in single:
            parent_id = chain[0]["run"]["resumed_from"]
            parent = single[parent_id]
            if parent_id in seen or parent["end"]["outcome"] != "infra_failure":
                raise UnscoredRun(f"Invalid recovery chain at {parent_id}")
            if parent["run"]["budget"] != chain[0]["run"]["budget"]:
                raise UnscoredRun(f"Recovery changed the trial budget after {parent_id}")
            seen.add(parent_id)
            chain.insert(0, parent)
        if len(chain) == 1:
            continue
        absorbed.update(x["run"]["run_id"] for x in chain[:-1])
        merged = json.loads(json.dumps(m))
        merged["run"]["chain"] = [x["run"]["run_id"] for x in chain]
        calls = [dict(c, run_id=x["run"]["run_id"]) for x in chain for c in x["calls"]]
        merged["calls"] = calls
        e = merged["efficiency"]
        for k in ("llm_calls", "llm_calls_answered", "llm_calls_unanswered", "unanswered_retried", "unanswered_continuation_error",
                  "unanswered_other", "decisions", "decisions_valid", "decisions_invalid", "decisions_errored", "tool_calls",
                  "tool_calls_executed", "tool_calls_not_ok", "actions_moving", "actions_moving_refused", "segments",
                  "continuation_restarts", "wall_time_s"):
            vals = [x["efficiency"].get(k) for x in chain]
            if k == "actions_moving_refused" and any(k not in x["efficiency"] for x in chain):
                continue              # Earlier metrics can omit this field.
            e[k] = None if any(v is None for v in vals) else round(sum(vals), 1) if k == "wall_time_s" else sum(vals)
        e["time_breakdown_s"] = {k: (None if any(x["efficiency"]["time_breakdown_s"].get(k) is None for x in chain)
                                     else round(sum(x["efficiency"]["time_breakdown_s"][k] for x in chain), 3))
                                 for k in m["efficiency"]["time_breakdown_s"]}
        e["latency_s"] = latency_stats(calls)
        e["seconds_per_decision"] = round(e["wall_time_s"] / e["decisions"], 2) if e["wall_time_s"] is not None and e["decisions"] else None
        merged["tokens"] = token_totals(calls)
        costs = [x["cost"] for x in chain]
        c = merged["cost"]
        c["usd"] = None if any(x["usd"] is None for x in costs) else round(sum(x["usd"] for x in costs), 6)
        order = ("ok", "unverified_price", "partial", "no_price", "not_applicable")
        c["status"] = max((x["status"] for x in costs), key=lambda s: order.index(s) if s in order else len(order))
        c["usd_per_decision"] = round(c["usd"] / e["decisions"], 6) if c["usd"] is not None and e["decisions"] else None
        rates = [x.get("usd_platform_rate") for x in costs]
        c["usd_platform_rate"] = None if any(v is None for v in rates) else round(sum(rates), 6)
        merged["warnings"] = [f"{x['run']['run_id']}: {w}" for x in chain for w in x["warnings"]]
        by_id[m["run"]["run_id"]] = merged
    for m in ms:
        if m["run"]["run_id"] not in absorbed:
            out.append(by_id[m["run"]["run_id"]])
    return out


COLUMNS = ("category", "task_id", "task", "repeat", "model", "effort", "platform", "harness_config", "harness_version", "run_id",
           "outcome", "counts_for_rates", "judged_success", "judged_steps_succeeded", "judged_steps_total", "judged_per_step_success",
           "interventions",
           "wall_time_s", "model_time_s", "tool_time_s", "robot_motion_time_s", "llm_calls", "llm_calls_unanswered",
           "latency_mean_s", "latency_median_s", "latency_p90_s", "latency_max_s", "decisions", "decisions_invalid",
           "tool_calls_executed", "actions_moving", "input_tokens", "cache_read_tokens", "cache_write_tokens",
           "output_tokens", "reasoning_tokens", "cost_usd", "cost_status", "price_basis", "cost_usd_platform_rate",
           "self_report", "limit_reached", "self_report_text", "resumed_from", "warnings")


def row(m: dict[str, Any]) -> dict[str, Any]:
    """One row of the long per-run table from a metrics record."""
    r, e, t, c, o, end = m["run"], m["efficiency"], m["tokens"], m["cost"], m["judgment"], m["end"]
    tb, lat = e["time_breakdown_s"], e["latency_s"]
    return {
        "category": r.get("category"), "task_id": r.get("task_id"), "task": r.get("task"), "repeat": r.get("repeat"),
        "model": r.get("model"), "effort": r.get("effort"), "platform": r.get("platform"),
        "harness_config": r.get("harness_config"), "harness_version": r.get("harness_version"), "run_id": r.get("run_id"),
        "outcome": end["outcome"], "counts_for_rates": end["counts_for_rates"], "judged_success": o.get("success"),
        "judged_steps_succeeded": o.get("steps_succeeded"), "judged_steps_total": o.get("steps_total"),
        "judged_per_step_success": o.get("per_step_success_rate"), "interventions": o.get("interventions"),
        "wall_time_s": e["wall_time_s"],
        "model_time_s": tb.get("model"), "tool_time_s": tb.get("tools"), "robot_motion_time_s": tb.get("robot_motion"),
        "llm_calls": e["llm_calls"], "llm_calls_unanswered": e["llm_calls_unanswered"],
        "latency_mean_s": lat["mean"], "latency_median_s": lat["median"], "latency_p90_s": lat["p90"], "latency_max_s": lat["max"],
        "decisions": e["decisions"], "decisions_invalid": e["decisions_invalid"],
        "tool_calls_executed": e["tool_calls_executed"], "actions_moving": e["actions_moving"],
        "input_tokens": t["input_total"], "cache_read_tokens": t["cache_read"], "cache_write_tokens": t["cache_write"],
        "output_tokens": t["output"], "reasoning_tokens": t["reasoning"], "cost_usd": c["usd"], "cost_status": c["status"],
        "price_basis": c.get("price_basis"), "cost_usd_platform_rate": c.get("usd_platform_rate"),
        "self_report": end["self_report"], "limit_reached": end.get("limit_reached"),
        "self_report_text": end.get("done_claim") or end.get("give_up_reason"),      # the done claim or the give_up reason
        "resumed_from": r.get("resumed_from"), "warnings": len(m["warnings"]),
    }


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def _mean(values: list[Any], digits: int = 3) -> float | None:
    """The mean, or None when there is nothing or any value is unknown (an unknown is never treated as 0)."""
    if not values or any(v is None for v in values):
        return None
    return round(statistics.fmean(values), digits)


def group_stats(g: list[dict[str, Any]]) -> dict[str, Any]:
    """The rates and typical efficiency and cost of a set of runs (one table cell). Rates, means and medians are over
    the runs that count (docs/metrics.md). The three self-report rates are over the counted runs whose ending is a
    self-report (success / failure / none_at_limit), so they add up to 1. The two cost-per-success figures are different
    things and are never mixed: cost_per_judged_success = cost of the labelled runs / human-judged successes;
    cost_per_self_reported_done = cost of the counted runs / runs the model declared done (self-reported success)."""
    cnt = [m for m in g if m["end"]["counts_for_rates"]]
    lab = [m for m in cnt if isinstance(m["judgment"].get("success"), bool)]
    done = [m for m in cnt if m["end"]["self_report"] == "success"]      # the self-report as it counts (judge overrides included)
    succ = [m for m in lab if m["judgment"]["success"]]
    steps = [m["judgment"]["per_step_success_rate"] for m in cnt if m["judgment"].get("per_step_success_rate") is not None]
    rep = [m for m in cnt if m["end"]["self_report"] in SELF_REPORTS]
    by = {v: sum(1 for m in rep if m["end"]["self_report"] == v) for v in SELF_REPORTS}

    def vals(get):
        return [get(m) for m in cnt]

    def med(get):
        v = [x for x in vals(get) if x is not None]
        return round(statistics.median(v), 3) if v else None

    costs = vals(lambda m: m["cost"]["usd"])
    lab_costs = [m["cost"]["usd"] for m in lab]
    pooled = [c["latency_s"] for m in cnt for c in m["calls"] if c["answered"] and c["latency_s"] is not None]
    priced = bool(cnt) and all(c is not None for c in costs)
    return {
        "runs": len(g), "runs_counted": len(cnt), "runs_labelled": len(lab),
        "success_rate": _rate(len(succ), len(lab)),
        "per_step_success_mean": round(statistics.fmean(steps), 4) if steps else None, "runs_with_steps": len(steps),
        "runs_self_report": len(rep),
        "self_report_success_rate": _rate(by["success"], len(rep)),
        "self_report_failure_rate": _rate(by["failure"], len(rep)),
        "none_at_limit_rate": _rate(by["none_at_limit"], len(rep)),
        "none_at_limit_decisions": sum(1 for m in rep if m["end"].get("limit_reached") == "decisions"),
        "none_at_limit_minutes": sum(1 for m in rep if m["end"].get("limit_reached") == "minutes"),
        "wall_time_s_mean": _mean(vals(lambda m: m["efficiency"]["wall_time_s"]), 1),
        "wall_time_s_median": med(lambda m: m["efficiency"]["wall_time_s"]),
        "llm_calls_mean": _mean(vals(lambda m: m["efficiency"]["llm_calls"]), 2),
        "llm_calls_median": med(lambda m: m["efficiency"]["llm_calls"]),
        "decisions_mean": _mean(vals(lambda m: m["efficiency"]["decisions"]), 2),
        "decisions_median": med(lambda m: m["efficiency"]["decisions"]),
        "latency_mean_s_median": med(lambda m: m["efficiency"]["latency_s"]["mean"]),
        "latency_pooled_median_s": round(statistics.median(pooled), 3) if pooled else None,
        "input_tokens_mean": _mean(vals(lambda m: m["tokens"]["input_total"]), 0),
        "output_tokens_mean": _mean(vals(lambda m: m["tokens"]["output"]), 0),
        "cost_usd_mean": _mean(costs, 4), "cost_usd_total": round(sum(costs), 4) if priced else None,
        "cost_per_judged_success": (round(sum(lab_costs) / len(succ), 4)
                                   if succ and all(c is not None for c in lab_costs) else None),
        "cost_per_self_reported_done": round(sum(costs) / len(done), 4) if done and priced else None,
        "cost_status": "ok" if cnt and all(m["cost"]["status"] == "ok" for m in cnt) else ("n/a" if not cnt else "see runs"),
    }


def _task_key(m: dict[str, Any]) -> tuple:
    r = m["run"]
    return (r.get("category") or "", r.get("task_id") or "", r.get("task") or "")


def _model_columns(ms: list[dict[str, Any]]) -> dict[tuple, str]:
    """(model, effort, harness config) -> column label. The harness config is in the label only where one model and
    effort ran under more than one, so that runs under different harness settings are never put in one cell."""
    keys = sorted({(m["run"].get("model") or "?", m["run"].get("effort") or "", m["run"].get("harness_config") or "")
                   for m in ms})
    several = {(mo, ef) for mo, ef, _ in keys if sum(1 for k in keys if k[:2] == (mo, ef)) > 1}
    return {k: f"{k[0]} / {k[1]}" + (f" @ {k[2] or '(config without a harness file)'}" if k[:2] in several else "") for k in keys}


def _column_of(m: dict[str, Any]) -> tuple:
    r = m["run"]
    return (r.get("model") or "?", r.get("effort") or "", r.get("harness_config") or "")


def summarise(ms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """group_stats per (task, model, effort, harness config), as a flat list."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for m in ms:
        groups.setdefault(_task_key(m) + _column_of(m), []).append(m)
    return [{"category": k[0] or None, "task_id": k[1] or None, "task": k[1] or k[2], "task_text": k[2], "model": k[3],
             "effort": k[4] or None, "harness_config": k[5] or None, **group_stats(g)} for k, g in groups.items()]


def pivot(ms: list[dict[str, Any]]) -> dict[str, Any]:
    """The results table: one row per task (category, task id, task text), one column per model; each cell is the
    group_stats of that task's runs with that model. A last row holds every task together."""
    cols = _model_columns(ms)
    rows = []
    for key in sorted({_task_key(m) for m in ms}):
        cells = {}
        for ck, label in cols.items():
            g = [m for m in ms if _task_key(m) == key and _column_of(m) == ck]
            cells[label] = group_stats(g) if g else None
        rows.append({"category": key[0] or None, "task_id": key[1] or None, "task": key[2], "cells": cells})
    total = {label: group_stats([m for m in ms if _column_of(m) == ck]) for ck, label in cols.items()}
    return {"columns": list(cols.values()), "rows": rows, "all_tasks": total}


def _cell(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v).replace("|", "/").replace("\n", " ")


#: The cell of the results table, in order: (label, statistic, unit). The CSV pivot has the same statistics per model.
PIVOT_FIELDS = (
    ("Runs", "runs", ""), ("Counted", "runs_counted", ""), ("Judged", "runs_labelled", ""),
    ("Success rate", "success_rate", ""), ("Mean step completion", "per_step_success_mean", ""),
    ("Done rate", "self_report_success_rate", ""), ("Give-up rate", "self_report_failure_rate", ""),
    ("Limit reached", "none_at_limit_rate", ""),
    ("Mean duration", "wall_time_s_mean", " s"), ("Mean model calls", "llm_calls_mean", ""),
    ("Median reply time", "latency_mean_s_median", " s"), ("Mean decisions", "decisions_mean", ""),
    ("Mean input tokens", "input_tokens_mean", ""), ("Mean output tokens", "output_tokens_mean", ""),
    ("Mean cost", "cost_usd_mean", " USD"),
)


def _pivot_cell(s: dict[str, Any] | None) -> str:
    if s is None:
        return "—"
    lines = [f"Runs {s['runs']} ({s['runs_counted']} counted, {s['runs_labelled']} judged)"]
    lines += [f"{name} {_cell(s[key])}{unit if s[key] is not None else ''}" for name, key, unit in PIVOT_FIELDS[3:]]
    return "<br>".join(lines)


def to_markdown(ms: list[dict[str, Any]]) -> str:
    """The results table (task x model), the group summary with the cost-per-success figures and the long per-run
    table, as Markdown (definitions: docs/metrics.md)."""
    pv = pivot(ms)
    out = ["## Results by task and model", "",
           "Success and step completion come from human judgments. The done, give-up and limit rates "
           "cover runs that ended in one of these three ways. Median reply time is the median of per-run means. "
           "Costs use published API prices.", "",
           "| Category | Task ID | Task | " + " | ".join(pv["columns"]) + " |", "|" + "---|" * (3 + len(pv["columns"]))]
    for r in pv["rows"]:
        out.append("| " + " | ".join([_cell(r["category"]), _cell(r["task_id"]), _cell(r["task"])]
                                     + [_pivot_cell(r["cells"][c]) for c in pv["columns"]]) + " |")
    out.append("| — | — | All tasks | " + " | ".join(_pivot_cell(pv["all_tasks"][c]) for c in pv["columns"]) + " |")

    sh = ("Task", "Model", "Harness", "Runs (counted/judged)", "Limits (decisions/time)", "Median duration (s)",
          "Median calls", "Median decisions", "Median reply time across calls (s)", "Total cost (USD)",
          "Cost per judged success (USD)", "Cost per done claim (USD)")
    out += ["", "## Summary by task, model and harness", "",
            "Cost per judged success divides the cost of all judged runs by the number of successes. "
            "Cost per done claim divides the cost of all counted runs by the number of done claims.", "",
            "| " + " | ".join(sh) + " |", "|" + "---|" * len(sh)]
    for s in summarise(ms):
        out.append("| " + " | ".join(_cell(v) for v in (
            s["task"], f"{s['model']} / {s['effort']}", s["harness_config"],
            f"{s['runs']} ({s['runs_counted']}/{s['runs_labelled']})", f"{s['none_at_limit_decisions']}/{s['none_at_limit_minutes']}",
            s["wall_time_s_median"], s["llm_calls_median"], s["decisions_median"], s["latency_pooled_median_s"],
            s["cost_usd_total"], s["cost_per_judged_success"], s["cost_per_self_reported_done"])) + " |")

    head = ("Task", "Category", "Model", "Harness", "Run", "Outcome", "Success", "Steps completed", "Duration (s)",
            "Calls (unanswered)", "Reply time (s) mean/median/p90", "Decisions (invalid)",
            "Tokens in/cache read/out", "Cost (USD)", "Self-report")
    out += ["", "## Individual runs", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m in ms:
        x = row(m)
        steps = (f"{x['judged_steps_succeeded']}/{x['judged_steps_total']}" if x["judged_steps_total"] else None)
        cost = None if x["cost_usd"] is None else f"{x['cost_usd']:.4f}" + ("" if x["cost_status"] == "ok" else f" ({x['cost_status']})")
        out.append("| " + " | ".join(_cell(v) for v in (
            x["task_id"] or x["task"], x["category"], f"{x['model']} / {x['effort']}", x["harness_config"], x["run_id"],
            x["outcome"] + ("" if x["counts_for_rates"] else " (excluded)"), x["judged_success"], steps, x["wall_time_s"],
            f"{x['llm_calls']} ({x['llm_calls_unanswered']})",
            f"{_cell(x['latency_mean_s'])}/{_cell(x['latency_median_s'])}/{_cell(x['latency_p90_s'])}",
            f"{x['decisions']} ({x['decisions_invalid']})",
            f"{x['input_tokens']}/{x['cache_read_tokens']}/{x['output_tokens']}", cost or x["cost_status"],
            x["self_report"] + (f" ({x['limit_reached']})" if x["limit_reached"] else ""))) + " |")
    return "\n".join(out) + "\n"


def write_csv(ms: list[dict[str, Any]], path: Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for m in ms:
            w.writerow(row(m))


#: Per model in the pivot CSV: the cell of the results table plus the limit counts and the cost-per-success figures.
PIVOT_CSV_STATS = tuple(k for _, k, _ in PIVOT_FIELDS) + (
    "runs_self_report", "none_at_limit_decisions", "none_at_limit_minutes", "latency_pooled_median_s",
    "cost_usd_total", "cost_per_judged_success", "cost_per_self_reported_done", "cost_status")


def write_pivot_csv(ms: list[dict[str, Any]], path: Path) -> None:
    """The results table as CSV: one row per task, and for every model one column per statistic (`<model> | <stat>`)."""
    pv = pivot(ms)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "task_id", "task"] + [f"{c} | {k}" for c in pv["columns"] for k in PIVOT_CSV_STATS])
        for r in pv["rows"] + [{"category": None, "task_id": None, "task": "(all tasks)", "cells": pv["all_tasks"]}]:
            w.writerow([r["category"], r["task_id"], r["task"]]
                       + [(r["cells"][c] or {}).get(k) for c in pv["columns"] for k in PIVOT_CSV_STATS])


def run_dirs(paths: list[Path]) -> list[Path]:
    """Run directories among `paths`: a directory holding turns.jsonl or provenance.json is one; any other directory
    stands for the runs directly inside it (names starting with `_` left out)."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if (p / "turns.jsonl").is_file() or (p / "provenance.json").is_file():
            out.append(p)
        elif p.is_dir():
            out += sorted(d for d in p.iterdir() if d.is_dir() and not d.name.startswith("_")
                          and ((d / "turns.jsonl").is_file() or (d / "provenance.json").is_file()))
        else:
            raise SystemExit(f"not a run directory: {p}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="run directories, or directories of runs")
    ap.add_argument("--prices", type=Path, default=None, help=f"price table (default {DEFAULT_PRICES.name} in configs/)")
    ap.add_argument("--print", dest="show", action="store_true", help="print the metrics; write nothing into the run directories")
    ap.add_argument("--no-write", action="store_true", help="with the table outputs: compute in memory, leave the run directories untouched")
    ap.add_argument("--csv", type=Path, default=None, help="write the long per-run table as CSV")
    ap.add_argument("--md", type=Path, default=None,
                    help="write the results table (task x model), the group summary and the per-run table as Markdown")
    ap.add_argument("--pivot-csv", type=Path, default=None, help="write the results table (rows = tasks, columns = models) as CSV")
    ap.add_argument("--merge-resumed", action="store_true", help="tables: one row per episode (a resumed run is added to the run it continues)")
    ap.add_argument("--only-runs", action="store_true", help="tables: leave out preflight and other non-`run` modes")
    a = ap.parse_args(argv)
    prices = load_prices(a.prices)
    tables = [x for x in (a.csv, a.md, a.pivot_csv) if x]
    ms = []
    for d in run_dirs(a.paths):
        try:
            m = compute(d, prices) if (a.show or a.no_write) else write_metrics(d, a.prices)
        except UnscoredRun as exc:
            if not tables:
                raise SystemExit(str(exc)) from exc
            print(f"Skipping {exc}", file=sys.stderr)
            continue
        ms.append(m)
        if a.show:
            print(json.dumps({k: v for k, v in m.items() if k != "calls"}, indent=1, ensure_ascii=False, default=str))
        elif not tables:
            e, c = m["efficiency"], m["cost"]
            print(f"{d.name}: {m['end']['outcome']}, {e['decisions']} decisions, {e['llm_calls']} LLM calls, "
                  f"{e['wall_time_s']} s, cost {c['usd']} USD ({c['status']})" + (f", {len(m['warnings'])} warning(s)" if m["warnings"] else ""))
    if a.only_runs:
        ms = [m for m in ms if m["run"].get("mode") in (None, "run")]
    if a.merge_resumed:
        try:
            ms = merge_resumed(ms, prices)
        except UnscoredRun as exc:
            raise SystemExit(str(exc)) from exc
    if tables and not ms:
        raise SystemExit("no runs to tabulate")
    if a.csv:
        write_csv(ms, a.csv)
    if a.md:
        Path(a.md).write_text(to_markdown(ms), encoding="utf-8")
    if a.pivot_csv:
        write_pivot_csv(ms, a.pivot_csv)
    for x in tables:
        print(f"wrote {x} ({len(ms)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
