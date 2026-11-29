"""Offline regression tests for the SWO69 matrix and current checkpoint format."""

import csv
import io
import os
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyze_kg_quality import gold_metrics, match_gold_to_node, attach_entity_matches
from compute_discovery_metrics import main as discovery
from extract_gold_annotations import gold_musique
from swo69_entity_matches import cosine_matches, embed_terms
from perturb_kg import main as perturb
from run_swo69 import evaluate, matrix, openai_models, sample_ids


class Swo69Test(unittest.TestCase):
    def test_matrix_covers_published_conditions(self):
        cases = list(matrix("all"))
        self.assertEqual(
            [15, 30, 10], [len(list(matrix(p))) for p in ("e0", "e1", "e2")]
        )
        self.assertEqual(55, len({case[0] for case in cases}))
        for dataset in {case[2] for case in cases}:
            ids = sample_ids(dataset, 30)
            self.assertEqual(30, len(set(ids)))

    def test_plan_fixes_answer_model_for_every_condition(self):
        lines = subprocess.check_output([sys.executable, "scripts/run_swo69.py", "all", "--plan"], text=True).splitlines()
        self.assertEqual(55, len(lines))
        for line in lines:
            _, count, _, answer = line.split()
            self.assertEqual(("30", "qwen3.8:27b"), (count, answer))

    def test_openai_plan_is_offline_and_fixes_answer_model(self):
        env = {"PATH": os.environ["PATH"], "LLM_MODEL": "ignored",
               "SWO69_STRONG_MODEL": "strong", "SWO69_MID_MODEL": "mid", "SWO69_WEAK_MODEL": "weak"}
        output = subprocess.check_output(["./run_experiment_swo69_openai.sh", "all", "--plan"], env=env, text=True)
        rows = [line.split() for line in output.splitlines()]
        self.assertEqual(55, len(rows))
        for name, count, model, answer in rows:
            tier = "mid" if name.endswith("_mid") else "weak" if name.endswith("_weak") else "strong"
            self.assertEqual(("30", tier, "gpt-6-luna"), (count, model, answer))

    def test_openai_routes_all_five_systems_and_keeps_key_out_of_files(self):
        class StopBeforeInference(Exception):
            pass

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-key"}, clear=True):
            root = Path(tmp)
            models = openai_models()
            cases = [c for c in matrix("e1", models) if c[2] == "musique" and c[3] == models.weak]
            self.assertEqual(5, len(cases))
            for case in cases:
                with patch("run_swo69.subprocess.run", side_effect=StopBeforeInference) as run:
                    with self.assertRaises(StopBeforeInference):
                        evaluate(root, case, 1, "https://api.openai.com/v1", "openai", models)
                env = run.call_args.kwargs["env"]
                self.assertEqual("gpt-6-luna", env["LLM_MODEL"])
                self.assertEqual("gpt-6-luna", env["SWO69_ANSWER_MODEL"])
                self.assertEqual(models.weak, env["SWO69_EXTRACTION_MODEL"])
                for name in ("LLM_PROVIDER", "EMBED_PROVIDER", "EMBEDDING_PROVIDER", "SWO69_BACKEND"):
                    self.assertEqual("openai", env[name])
                for name in ("LLM_BASE_URL", "EMBEDDING_BASE_URL", "OPENAI_API_BASE"):
                    self.assertEqual("https://api.openai.com/v1", env[name])
                config = (root / case[0] / "config.json").read_text()
                self.assertNotIn("offline-test-key", config)
                self.assertEqual(models.embedding, json.loads(config)["shared"]["embeddingModel"])

    def test_openai_entity_embedding_request_and_index_order(self):
        response = {"data": [{"index": 1, "embedding": [2]}, {"index": 0, "embedding": [1]}]}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-key"}), \
                patch("swo69_entity_matches.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as send:
            result = embed_terms(["alpha", "beta"], "https://api.openai.com/v1", "text-embedding-3-small", "openai")
        req = send.call_args.args[0]
        self.assertEqual("https://api.openai.com/v1/embeddings", req.full_url)
        self.assertEqual("Bearer offline-test-key", req.get_header("Authorization"))
        self.assertEqual(["alpha", "beta"], json.loads(req.data)["input"])
        self.assertEqual([[1], [2]], result)

    def test_causal_rr_requires_positive_directed_edge(self):
        nodes = [{"id": v, "surface": v} for v in ("rain", "flood")]
        edge = {"source": "rain", "target": "flood", "label_true": True}
        gold = {"has_gold": True, "gold_edges": [edge]}
        def measure(direction):
            return gold_metrics("lightrag", "causal", nodes, [("rain", "flood")],
                                {"directed_edges": {direction}}, gold, "rain and flood")
        self.assertEqual(0, measure(("flood", "rain"))["rr"])
        self.assertEqual(1, measure(("rain", "flood"))["rr"])
        edge["label_true"] = False
        self.assertIsNone(measure(("rain", "flood"))["rr"])
        self.assertEqual(1, measure(("rain", "flood"))["rr_false"])

    def test_branched_dependencies(self):
        steps = [{"question": q, "answer": v} for q, v in
                 [("first", "Paris"), ("second", "France"), ("#1 and #2", "Europe")]]
        gold = gold_musique({"question_decomposition": steps, "answer": "Europe"})
        self.assertEqual([("Paris", "Europe"), ("France", "Europe")],
                         [(r["source"], r["target"]) for r in gold["gold_edges"]])

    def test_semantic_matches_replayed_without_model(self):
        nodes = [{"id": v, "surface": v} for v in ("doctor", "dentist")]
        embeddings = {"physician": [1, 0], "doctor": [0.9, 0.1], "dentist": [0.8, 0.6]}
        gold = {"gold_entities": ["physician"], "gold_entity_aliases": {}}
        scores = cosine_matches(gold, nodes, lambda terms: [embeddings[t] for t in terms])
        attach_entity_matches(nodes, scores)
        self.assertEqual("doctor", match_gold_to_node("physician", [], nodes))
        self.assertEqual({}, scores["dentist"])

    def test_short_and_empty_retrieval_and_weighted_efr(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "per_question").mkdir()
            ids = sample_ids("musique", 2)
            rows = [{"sampleId": sid, "retrievedContexts": ctx, "processedChunks": n, "malformedChunks": f}
                    for sid, ctx, n, f in zip(ids, [[], ["irrelevant"]], [1, 9], [1, 0])]
            (root / "per_question/lightrag.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(0, discovery(["--run-dir", str(root)]))
            with (root / "discovery_metrics/discovery_metrics_per_sample.csv").open() as source:
                self.assertEqual(["0.0", "0.0"], [r["rh_at_5"] for r in csv.DictReader(source)])
            with (root / "discovery_metrics/discovery_metrics_by_condition.csv").open() as source:
                self.assertEqual(0.1, float(next(csv.DictReader(source))["efr"]))

    def test_light_v2_control_and_perturbed_evidence(self):
        graph = {
            "formatVersion": 2,
            "nodes": [{"id": "A", "source_id": "c"}, {"id": "B", "source_id": "c"}],
            "edges": [
                {
                    "source": "A",
                    "target": "B",
                    "description": "related",
                    "source_id": "c",
                    "weight": "2", "keywords": "old keyword",
                }
            ],
            "chunks": {"c": {"content": "original passage", "full_doc_id": "doc"}},
            "chunkVectors": {"c": {"vector": [1.0, 0.0]}},
        }
        with TemporaryDirectory() as directory:
            source = Path(directory) / "original.json"
            source.write_text(json.dumps(graph))
            for condition in ("p0", "p4"):
                target = Path(directory) / condition / "knowledge-graph.json"
                self.assertEqual(
                    0,
                    perturb(
                        [
                            "--system",
                            "lightrag",
                            "--snapshot",
                            str(source),
                            "--perturbation",
                            condition,
                            "--out",
                            str(target),
                        ]
                    ),
                )
                output = json.loads(target.read_text())
                self.assertNotIn("formatVersion", output)
                if condition == "p0":
                    self.assertEqual(graph["edges"], output["edges"])
                else:
                    self.assertEqual({"source": "A", "target": "B", "weight": "2",
                                      "source_id": "c", "description": ""}, output["edges"][0])
                chunks = json.loads(target.with_name("chunks.json").read_text())
                self.assertEqual("original passage", chunks[0]["content"])
                self.assertEqual("c", chunks[0]["id"])



if __name__ == "__main__":
    unittest.main()
