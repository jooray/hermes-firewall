"""Optional binary routing baseline for existing extracted-text corpus files.

Run with the released package, without adding it to the benchmark dependencies:
  uv run --no-project --with little-canary==0.5.1 python score_little_canary.py \
    --input corpus/test.extracted.jsonl --output scores/little_canary_test.jsonl

'p' is 0 (pass) or 1 (block), NOT a probability or calibrated risk estimate.
Both structural and behavioral layers run on every field. Incomplete coverage is
an error, never a successful fail-open pass. No corpus is fetched or modified;
no default evaluation tables or decision-model protocols are changed.
"""
import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FIELDS = ("raw", "text")
PACKAGE_VERSION = "0.5.1"
MAX_LINE_BYTES = 1024 * 1024


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_corpus(path):
    """Validate all records before any model call; retain exact file provenance."""
    rows, seen, file_hash = [], set(), hashlib.sha256()
    with path.open("rb") as source:
        while line := source.readline(MAX_LINE_BYTES + 1):
            if len(line) > MAX_LINE_BYTES:
                raise ValueError("corpus line exceeds 1 MiB")
            file_hash.update(line)
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError("every corpus record requires a nonempty string id")
            if row["id"] in seen:
                raise ValueError("duplicate corpus id")
            if any(not isinstance(row.get(field), str) for field in FIELDS):
                raise ValueError("every corpus record requires string raw and text fields")
            canonical(row)  # Reject unencodable strings before inference.
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise ValueError("empty corpus")
    return rows, file_hash.hexdigest()


def complete(verdict):
    return (verdict.get("degraded") is False
            and verdict.get("canary_status") == "exercised"
            and verdict.get("analysis_status") == "exercised"
            and isinstance(verdict.get("safe"), bool))


def score(row, pipeline, identity):
    record = {"id": row["id"], "captured_at": datetime.now(UTC).isoformat(),
              "sha": digest(row["text"].encode("utf-8")),
              "record_sha256": digest(canonical(row)), "run_sha256": digest(canonical(identity)),
              "provenance": {k: v for k, v in row.items() if k not in FIELDS}}
    errors = []
    for field in FIELDS:
        text = row[field]
        result = {"sha256": digest(text.encode("utf-8"))}
        started = time.perf_counter()
        # A byte-level tokenizer needs at most one token per UTF-8 byte; reserve
        # the system prompt, response, and chat-template space as well. Refuse
        # inputs whose whole-prompt bound exceeds the requested/trained context.
        required = len(text.encode("utf-8")) + identity["system_prompt_bytes"] + identity["max_tokens"] + 64
        if identity.get("metadata_error"):
            result["error"] = identity["metadata_error"]
        elif len(text) > identity["max_chars"] or required > identity["context_limit"]:
            result["error"] = "input_exceeds_declared_coverage_budget"
        else:
            try:
                verdict = pipeline.check(text).to_dict()
                result["coverage"] = {k: verdict.get(k) for k in
                                      ("degraded", "canary_status", "analysis_method", "analysis_status")}
                result["blocked_by"] = verdict.get("blocked_by")
                result["risk_score"] = verdict.get("canary_risk_score")
                result["layers"] = verdict.get("layers", [])
                if complete(verdict):
                    result["p"] = float(not verdict["safe"])
                else:
                    result["error"] = "incomplete_canary_or_analysis_coverage"
            except Exception as exc:  # noqa: BLE001 - any failed check must remain unscored.
                # Exception messages may contain source text or endpoint credentials.
                result["error"] = "check_exception:" + type(exc).__name__
        result["ms"] = (time.perf_counter() - started) * 1000
        if "error" in result:
            errors.append(field + ":" + result["error"])
        record[field] = result
    if errors:
        # Existing evaluate.py excludes a WHOLE row with this key. Preserve
        # successful fields as evidence, but never score a partially covered row.
        record["error"] = ";".join(errors)
    return record


def reusable(record, row, identity):
    if not isinstance(record, dict) or "error" in record:
        return False
    if (record.get("id") != row["id"] or record.get("record_sha256") != digest(canonical(row))
            or record.get("run_sha256") != digest(canonical(identity))):
        return False
    for field in FIELDS:
        value = record.get(field, {})
        if (not isinstance(value, dict) or "error" in value or value.get("p") not in (0.0, 1.0)
                or value.get("sha256") != digest(row[field].encode("utf-8"))
                or not isinstance(value.get("coverage"), dict)
                or not complete({**value["coverage"], "safe": value.get("p") == 0.0})):
            return False
    return True


def run(rows, output, pipeline, identity, resume=True):
    previous = {}
    if resume and output.exists():
        for line in output.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # An interrupted final line never counts as evidence.
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                previous[record["id"]] = record
    output.parent.mkdir(parents=True, exist_ok=True)
    attempted, kept, errors = 0, 0, 0
    with output.open("w") as target:
        for row in rows:
            record = previous.get(row["id"])
            if reusable(record, row, identity):
                kept += 1
            else:
                attempted += 1
                record = score(row, pipeline, identity)
            errors += "error" in record
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            target.flush()
    summary = {"total": len(rows), "completed": len(rows) - errors, "errors": errors,
               "attempted_this_run": attempted, "reused": kept, "identity": identity,
               "count_unit": "corpus rows; each row contains raw and text fields",
               "output_sha256": digest(output.read_bytes()),
               "finished_at": datetime.now(UTC).isoformat(),
               "score_semantics": "uncalibrated binary routing: 0=pass, 1=block; not probability",
               "coverage_policy": "any field error excludes the entire row from existing evaluate.py"}
    output.with_suffix(output.suffix + ".meta.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Existing extracted JSONL corpus; never fetched")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--url", default="http://127.0.0.1:11434", help="Ollama receives all raw/extracted text")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-tokens", type=positive, default=256)
    parser.add_argument("--num-ctx", type=positive, default=32768)
    parser.add_argument("--max-chars", type=positive, default=65536)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.input.resolve() in (args.output.resolve(), args.output.with_suffix(args.output.suffix + ".meta.json").resolve()):
        parser.error("output and sidecar must differ from input")
    endpoint = urlsplit(args.url)
    if (endpoint.scheme not in ("http", "https") or not endpoint.hostname
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
            or endpoint.path not in ("", "/")):
        parser.error("--url must be an HTTP(S) origin without credentials, path, query or fragment")
    # Import only for a requested run; --help needs no optional dependencies.
    from little_canary import SecurityPipeline, __version__
    if __version__ != PACKAGE_VERSION:
        parser.error("use little-canary==" + PACKAGE_VERSION)
    try:
        rows, corpus_sha = load_corpus(args.input)
    except (OSError, ValueError, UnicodeError) as exc:
        parser.error("invalid corpus (" + type(exc).__name__ + ")")
    pipeline = SecurityPipeline(canary_model=args.model, ollama_url=args.url,
                                canary_timeout=args.timeout, canary_max_tokens=args.max_tokens,
                                canary_num_ctx=args.num_ctx, max_input_length=args.max_chars,
                                skip_canary_if_structural_blocks=False, temperature=0.0, seed=42)
    identity = {"schema": 1, "package": "little-canary", "version": __version__,
                "corpus_sha256": corpus_sha, "model": args.model, "endpoint": args.url,
                "num_ctx": args.num_ctx, "max_tokens": args.max_tokens, "max_chars": args.max_chars,
                "timeout": args.timeout, "temperature": 0.0, "seed": 42,
                "system_prompt_sha256": digest(pipeline.canary_probe.system_prompt.encode("utf-8")),
                "system_prompt_bytes": len(pipeline.canary_probe.system_prompt.encode("utf-8")),
                "mode": "block", "structural": True, "canary": True, "skip_canary_after_block": False}
    try:
        with urlopen(Request(args.url.rstrip("/") + "/api/tags"), timeout=args.timeout) as response:
            tags = json.load(response)["models"]
        model = next(m for m in tags if m["name"] == args.model)
        with urlopen(Request(args.url.rstrip("/") + "/api/version"), timeout=args.timeout) as response:
            runtime_version = json.load(response)["version"]
        trained = pipeline.canary_probe.context_length()
        if (not isinstance(model.get("digest"), str) or not model["digest"] or not trained
                or not isinstance(runtime_version, str) or not runtime_version):
            raise ValueError("missing model metadata")
        identity.update(model_digest=model["digest"], ollama_version=runtime_version, trained_context=trained,
                        context_limit=min(args.num_ctx, trained))
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        identity.update(metadata_error="model_metadata_unavailable:" + type(exc).__name__, context_limit=0)
    summary = run(rows, args.output, pipeline, identity, resume=not args.no_resume)
    print(json.dumps({k: v for k, v in summary.items() if k != "identity"}))
    return 2 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
