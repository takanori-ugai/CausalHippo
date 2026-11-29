"""Save gold-to-node cosine matches for offline SWO69 analysis and P3."""
import json
import os
from urllib.request import Request, urlopen

from kg_common import entity_variants, normalize_surface


def cosine_matches(gold, nodes, embed):
    import numpy as np

    references = sorted({v for name in gold["gold_entities"]
                         for v in entity_variants(name, gold["gold_entity_aliases"].get(name))})
    surfaces = {node["id"]: normalize_surface(node["surface"]) for node in nodes}
    terms = sorted(set(references) | {s for s in surfaces.values() if s})
    if not references or not surfaces or not terms:
        return {}
    vectors = []
    for i in range(0, len(terms), 64):
        batch = terms[i:i + 64]
        values = embed(batch)
        if len(values) != len(batch):
            raise ValueError("Missing entity embedding in batch")
        vectors.extend(values)
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid entity embedding")
    vectors /= norms
    indices = {s: i for i, s in enumerate(terms)}
    scores = vectors @ vectors[[indices[s] for s in references]].T
    result = {}
    for node_id, surface in surfaces.items():
        if surface:
            row = scores[indices[surface]]
            result[node_id] = {references[i]: float(row[i]) for i in np.flatnonzero(row >= 0.85)}
    return result


def embed_terms(texts, base, model, backend):
    body = json.dumps({"model": model, "input": texts}).encode()
    headers = {"Content-Type": "application/json"}
    if backend == "openai":
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
        endpoint = "/embeddings"
    else:
        endpoint = "/api/embed"
    request = Request(base + endpoint, data=body, headers=headers)
    with urlopen(request, timeout=300) as response:
        payload = json.load(response)
    if backend == "openai":
        data = sorted(payload["data"], key=lambda row: row["index"])
        if [row["index"] for row in data] != list(range(len(texts))):
            raise ValueError("Missing or duplicate OpenAI embedding index")
        return [row["embedding"] for row in data]
    return payload["embeddings"]


def save_matches(out, dataset, system, ids, base, model, backend="ollama"):
    from analyze_kg_quality import DEFAULT_GOLD, discover_snapshots, load_jsonl
    from compute_discovery_metrics import load_kg_for

    def embed(texts):
        return embed_terms(texts, base, model, backend)

    gold = {r["id"]: r for r in load_jsonl(DEFAULT_GOLD[dataset])}
    snapshots = discover_snapshots(out)[system]
    results = {}
    for sid in ids:
        if gold[sid]["has_gold"]:
            nodes, _, _ = load_kg_for(system, snapshots[sid])
            results[sid] = cosine_matches(gold[sid], nodes, embed)
    path = out / "entity_matches.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results))
    tmp.replace(path)
