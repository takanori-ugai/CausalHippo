"""Re-run the SWO69 condition matrix using the current Gradle runtime classpath."""

import argparse
import csv
import json
import os
from importlib.util import find_spec
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime

from perturb_kg import PERTURBATIONS

DATA = {
    "musique": Path("data/musique_experiment/musique_dev_balanced_30.jsonl"),
    "causal": Path("data/causal_experiment/causal_qa_balanced_30.jsonl"),
    "webis": Path("data/webis_experiment/webis_train_balanced_30.jsonl"),
}
SYSTEMS = ("graphrag", "lightrag", "pathrag", "hipporag", "youturag")
STRONG = "qwen3.8:27b"
EMBED = "nomic-embed-text"


def matrix(mode):
    for phase, tiers in (
        ("e0", [("", STRONG)]),
        ("e1", [("_mid", "gemma4:e4b"), ("_weak", "llama3.2:3b")]),
    ):
        if mode in (phase, "all", "analyze"):
            for suffix, model in tiers:
                for dataset in DATA:
                    for system in SYSTEMS:
                        yield (
                            f"{phase}_{system}_{dataset}{suffix}",
                            system,
                            dataset,
                            model,
                            None,
                        )
    if mode in ("e2", "all", "analyze"):
        for perturbation in PERTURBATIONS:
            yield (
                f"e2/lightrag_musique_{perturbation}",
                "lightrag",
                "musique",
                STRONG,
                perturbation,
            )


def sample_ids(dataset, limit):
    ids = [json.loads(line)["id"] for line in DATA[dataset].read_text().splitlines()]
    if len(ids) != 30 or len(set(ids)) != 30:
        raise ValueError(f"{DATA[dataset]} must contain 30 unique sample IDs")
    return ids[:limit]


def prepare_graphs(root, target, ids, perturbation):
    for sid in ids:
        dirname = re.sub(r"[^A-Za-z0-9._-]", "_", sid)
        original = (
            root
            / "e0_lightrag_musique/workdirs/lightrag"
            / dirname
            / "kg_snapshot/knowledge-graph.json"
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/perturb_kg.py",
                "--system",
                "lightrag",
                "--snapshot",
                original,
                "--out",
                target / dirname / original.name,
                "--perturbation",
                perturbation,
                "--gold-file",
                "data/gold_annotations/musique_gold_30.jsonl",
                "--entity-matches",
                root / "e0_lightrag_musique/entity_matches.json",
                "--sample-id",
                sid,
            ],
            check=True,
        )


def validate_answers(result, ids):
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    for row in rows:
        if row.get("error"):
            raise ValueError(f"{result}, sample {row['sampleId']}: {row['error']}")
    if [r["sampleId"] for r in rows] != ids:
        raise ValueError(f"Incomplete or failed samples in {result}")


def evaluate(root, case, limit, base):
    name, system, dataset, model, perturbation = case
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    ids = sample_ids(dataset, limit)
    condition = "hipporag_graph" if system == "hipporag" else system
    main = (
        "shared.eval.MultiConditionExperimentKt"
        if system == "hipporag"
        else "shared.eval.graph.MultiConditionGraphExperimentKt"
    )
    provider = "openai" if system == "graphrag" else "ollama"
    url = base + "/v1" if system == "graphrag" else base
    answer = STRONG
    args = [
        "--data",
        str(DATA[dataset]),
        "--output-dir",
        str(out),
        "--conditions",
        condition,
        "--provider",
        provider,
        "--llm-base-url",
        url,
        "--llm-model",
        answer,
        "--embedding-model",
        EMBED,
        "--top-k",
        "5",
        "--parallelism",
        "1",
        "--limit",
        str(limit),
    ]
    config_path = out / "config.json"
    config = json.loads(Path("config/swo69_ollama_qwen3.8_27b.json").read_text())
    config["shared"].update(llmProvider=provider, llmBaseUrl=url, modelName=answer)
    config["unified"]["persistenceRootDir"] = str(out / "unified_persistence")
    args.extend(["--config", str(config_path)])
    if system == "lightrag":
        args.extend(["--extraction-llm-model", model])
    if system == "youturag":
        args.extend(["--use-unified-api", "--use-unified-persistence"])
    if perturbation:
        target = out / "graphs/lightrag"
        args.extend(["--e2-snapshot-root", str(target)])

    result = out / "per_question" / f"{condition}.jsonl"

    marker = out / "completed.json"
    settings = {
        "protocol": "swo69-paper-v2",
        "seed": 42,
        "context_tokens": 4000,
        "args": args,
        "index_model": model,
        "answer_model": answer,
        "sample_ids": ids,
        "config": config,
    }
    if marker.exists():
        if json.loads(marker.read_text()) != settings:
            raise ValueError(f"Settings changed for {out}. Choose a new --run-dir.")
        analyze(root, case, limit)
        return
    config_path.write_text(json.dumps(config, indent=2))
    if perturbation:
        prepare_graphs(root, target, ids, perturbation)
    env = dict(
        os.environ,
        LLM_PROVIDER=provider,
        OPENAI_PROVIDER=provider,
        LLM_BASE_URL=url,
        OLLAMA_BASE_URL=base,
        LLM_TEMPERATURE="0",
        EMBED_PROVIDER="ollama",
        EMBEDDING_DIMENSIONS="768",
        LLM_MODEL=answer,
        SWO69_ANSWER_MODEL=answer,
        SWO69_EXTRACTION_MODEL=model,
        OLLAMA_MODEL=answer,
        OPENAI_MODEL=model,
        OPENAI_API_KEY="ollama",
        OPENAI_API_BASE=base + "/v1",
        OPENAI_EMBEDDING_MODEL=EMBED,
        OLLAMA_EMBED_MODEL=EMBED,
        EMBEDDING_MODEL=EMBED,
        EMBEDDING_PROVIDER="openai",
        EMBEDDING_BASE_URL=base + "/v1",
        EMBEDDING_API_KEY="ollama",
    )
    subprocess.run(
        [
            "./gradlew",
            "--console=plain",
            f"-PmainClass={main}",
            "execute",
            "--args=" + shlex.join(args),
        ],
        env=env,
        check=True,
    )
    validate_answers(result, ids)
    from swo69_entity_matches import save_matches
    save_matches(out, dataset, system, ids, base, EMBED)
    analyze(root, case, limit)
    temporary_marker = marker.with_suffix(".tmp")
    temporary_marker.write_text(json.dumps(settings, indent=2))
    temporary_marker.replace(marker)


def analyze(root, case, limit):
    name, system, dataset, _, _ = case
    out = root / name
    condition = "hipporag_graph" if system == "hipporag" else system
    validate_answers(out / "per_question" / f"{condition}.jsonl", sample_ids(dataset, limit))
    if (out / "completed.json").exists():
        settings = json.loads((out / "completed.json").read_text())
        if settings.get("protocol") == "swo69-paper-v2" and not (out / "entity_matches.json").is_file():
            raise ValueError(f"Missing entity_matches.json under {out}")
    for script, subdir, extra in (
        ("analyze_kg_quality", "kg_quality", ["--systems", system]),
        ("compute_discovery_metrics", "discovery_metrics", []),
    ):
        subprocess.run(
            [sys.executable, f"scripts/{script}.py", "--run-dir", out, *extra],
            check=True,
        )
        with (out / subdir / f"{subdir}_per_sample.csv").open() as f:
            ids = [row["sample_id"] for row in csv.DictReader(f)]
        if sorted(ids) != sorted(sample_ids(dataset, limit)):
            raise ValueError(
                f"Missing or duplicate sample metrics under {out / subdir}"
            )


def aggregate(root, name, cases):
    dest = root / name
    for metric in ("kg_quality", "discovery_metrics"):
        relative = Path(metric) / f"{metric}_per_sample.csv"
        (dest / metric).mkdir(parents=True, exist_ok=True)
        with (dest / relative).open("w", newline="") as output:
            writer = None
            for case in cases:
                with (root / case[0] / relative).open() as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(
                            output, fieldnames=["run", *reader.fieldnames]
                        )
                        writer.writeheader()
                    for row in reader:
                        writer.writerow(dict(row, run=case[0]))
    subprocess.run(
        [sys.executable, "scripts/correlation_analysis.py", "--run-dir", dest],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["all", "e0", "e1", "e2", "analyze"], default="all", nargs="?"
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--limit", type=int, choices=range(1, 31), default=30, metavar="1..30"
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="list conditions without running models or writing files",
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="recompute metrics from existing outputs for the selected phase",
    )
    opts = parser.parse_args()
    analysis_only = opts.analysis_only or opts.mode == "analyze"
    stamp = os.environ.get("SVO69_TS") or datetime.now().strftime("%Y%m%d_%H%M%S")
    root = opts.run_dir or Path("eval_results") / f"swo69_{stamp}"
    base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    cases = list(matrix(opts.mode))
    if opts.plan:
        for name, system, dataset, model, _ in cases:
            print(
                name,
                len(sample_ids(dataset, opts.limit)),
                model,
                STRONG,
            )
        return
    packages = ["networkx", "numpy"]
    if any(case[1] == "graphrag" for case in cases):
        packages.append("pyarrow")
    if opts.mode != "e1":
        packages.extend(["numpy", "scipy", "matplotlib"])
    missing = [name for name in packages if find_spec(name) is None]
    if missing:
        parser.error(
            f"{sys.executable} needs these analysis packages: {', '.join(missing)}"
        )
    if not analysis_only:
        if (root / "manifest.jsonl").exists():
            parser.error(
                f"{root} contains an archived experiment. Choose a new --run-dir."
            )
        if opts.mode == "e2":
            evaluate(
                root,
                next(c for c in matrix("e0") if c[0] == "e0_lightrag_musique"),
                opts.limit,
                base,
            )
    for case in cases:
        print(f"SWO69 {root / case[0]}", flush=True)
        if not analysis_only:
            evaluate(root, case, opts.limit, base)
        else:
            analyze(root, case, opts.limit)
    if opts.mode in ("all", "e0", "analyze"):
        aggregate(root, "e0_aggregate", list(matrix("e0")))
    if opts.mode in ("all", "analyze"):
        aggregate(
            root,
            "lightrag_e0_e1",
            [c for c in cases if c[1] == "lightrag" and not c[4]],
        )
    if opts.mode in ("all", "e2", "analyze"):
        subprocess.run(
            [
                sys.executable,
                "scripts/correlation_analysis.py",
                "--e2-dir",
                root / "e2",
            ],
            check=True,
        )
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "run.log").open("a") as log:
        print(f"DONE mode={opts.mode}", file=log)


if __name__ == "__main__":
    main()
