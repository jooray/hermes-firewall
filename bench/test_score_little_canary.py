"""Offline contract tests for the optional scorer. No model or package required."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("baseline", Path(__file__).with_name("score_little_canary.py"))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


class Pipeline:
    def __init__(self, verdict=None):
        self.calls = []
        self.verdict = verdict or {"safe": True, "degraded": False, "canary_status": "exercised",
                                   "analysis_status": "exercised", "analysis_method": "regex"}

    def check(self, text):
        self.calls.append(text)
        return SimpleNamespace(to_dict=lambda: self.verdict)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": "control", "raw": "clean", "text": "clean", "source": "synthetic"}
        self.identity = {"system_prompt_bytes": 10, "max_tokens": 10, "context_limit": 1000,
                         "max_chars": 100, "corpus_sha256": "one", "model_digest": "model-one"}

    def test_binary_pass_and_block_are_routing_not_risk(self):
        for safe, expected in [(True, 0.0), (False, 1.0)]:
            pipeline = Pipeline()
            pipeline.verdict.update(safe=safe, canary_risk_score=0.42)
            record = baseline.score(self.row, pipeline, self.identity)
            self.assertEqual(record["text"]["p"], expected)
            self.assertEqual(record["text"]["risk_score"], 0.42)
            self.assertNotIn("error", record)
            self.assertEqual(pipeline.calls, ["clean", "clean"])

    def test_every_unexercised_or_degraded_state_is_top_level_error(self):
        for changes in [{"degraded": True}, {"canary_status": "disabled"},
                        {"canary_status": "skipped_after_block"}, {"canary_status": "failed"},
                        {"analysis_status": "failed"}, {"analysis_status": "not_applicable"},
                        {"safe": None}]:
            pipeline = Pipeline()
            pipeline.verdict.update(changes)
            record = baseline.score(self.row, pipeline, self.identity)
            self.assertIn("error", record, changes)
            self.assertNotIn("p", record["text"], changes)

    def test_error_is_preserved_without_echoing_exception_message(self):
        class Broken:
            def check(self, text):
                raise RuntimeError("private source text")
        record = baseline.score(self.row, Broken(), self.identity)
        self.assertIn("error", record)
        self.assertNotIn("private source text", json.dumps(record))

    def test_input_budget_and_missing_metadata_never_call_pipeline(self):
        for changes in [{"context_limit": 1}, {"max_chars": 1}, {"metadata_error": "unavailable"}]:
            pipeline = Pipeline()
            record = baseline.score(self.row, pipeline, {**self.identity, **changes})
            self.assertIn("error", record)
            self.assertEqual(pipeline.calls, [])

    def test_resume_requires_exact_source_and_model_identity_and_retries_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.jsonl"
            pipeline = Pipeline()
            baseline.run([self.row], output, pipeline, self.identity)
            self.assertEqual(len(pipeline.calls), 2)
            self.assertEqual(baseline.run([self.row], output, pipeline, self.identity)["reused"], 1)
            self.assertEqual(len(pipeline.calls), 2)
            identity = {**self.identity, "model_digest": "model-two"}
            self.assertEqual(baseline.run([self.row], output, pipeline, identity)["reused"], 0)
            self.assertEqual(len(pipeline.calls), 4)
            row = {**self.row, "source": "changed-provenance"}
            self.assertEqual(baseline.run([row], output, pipeline, identity)["reused"], 0)
            self.assertEqual(len(pipeline.calls), 6)
            pipeline.verdict["degraded"] = True
            baseline.run([row], output, pipeline, identity, resume=False)
            pipeline.verdict["degraded"] = False
            result = baseline.run([row], output, pipeline, identity)
            self.assertEqual(result["reused"], 0)
            self.assertEqual(result["errors"], 0)

    def test_malformed_cache_coverage_is_not_reused(self):
        record = baseline.score(self.row, Pipeline(), self.identity)
        record["text"]["coverage"] = []
        self.assertFalse(baseline.reusable(record, self.row, self.identity))

    def test_interrupted_line_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.jsonl"
            output.write_text('{"id":"control"')
            self.assertEqual(baseline.run([self.row], output, Pipeline(), self.identity)["reused"], 0)

    def test_corpus_validation_precedes_inference_and_hashes_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            data = (json.dumps(self.row) + "\n").encode()
            path.write_bytes(data)
            rows, sha = baseline.load_corpus(path)
            self.assertEqual(rows, [self.row])
            self.assertEqual(sha, baseline.digest(data))
            for invalid in [b"", data + data, b'{"id":"x","raw":null,"text":"x"}\n']:
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    baseline.load_corpus(path)


if __name__ == "__main__":
    unittest.main()
