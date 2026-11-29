"""Offline regression tests for the SWO69 matrix and current checkpoint format."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from perturb_kg import main as perturb
from run_swo69 import matrix, sample_ids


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
                    "weight": "2",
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
                if condition == "p0":
                    self.assertEqual(graph, output)
                else:
                    self.assertNotIn("formatVersion", output)
                    self.assertEqual(
                        dict(graph["edges"][0], description=""), output["edges"][0]
                    )
                    chunks = json.loads(target.with_name("chunks.json").read_text())
                    self.assertEqual("original passage", chunks[0]["content"])
                    self.assertEqual("c", chunks[0]["id"])


if __name__ == "__main__":
    unittest.main()
