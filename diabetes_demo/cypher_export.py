"""Serialize a KB snapshot to plain Cypher for an empty Neo4j database."""
from __future__ import annotations

import json
import math
from pathlib import Path


NODE_KEYS = {
    "SourceDocument": "id", "DocumentChunk": "id", "Entity": "key", "Fact": "id",
}


def identifier(value: str) -> str:
    return "`" + value.replace("`", "``") + "`"


def literal(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Cannot export non-finite numeric properties")
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(identifier(key) + ": " + literal(item)
                                for key, item in sorted(value.items())) + "}"
    raise TypeError(f"Unsupported KB property type: {type(value).__name__}")


def export_snapshot(snapshot: dict, output: Path) -> dict:
    """Preserve properties, labels, embeddings and parallel edges; never delete data."""
    nodes, edges = snapshot["nodes"], snapshot["relationships"]
    anchors, dimensions = {}, set()
    lines = [
        "// KB export: import ONCE into an empty database (Neo4j 5.26).",
        "// Includes embeddings. CREATE preserves parallel relationships.",
        f"// Nodes: {len(nodes)}; relationships: {len(edges)}.",
    ]
    for label, key in NODE_KEYS.items():
        lines.append(f"CREATE CONSTRAINT {identifier('kb_export_' + label.lower())} IF NOT EXISTS "
                     f"FOR (n:{identifier(label)}) REQUIRE n.{identifier(key)} IS UNIQUE;")
    identities = set()
    for node in sorted(nodes, key=lambda n: n["id"]):
        properties = node["properties"]
        primary = next((label for label in NODE_KEYS if label in node["labels"]), None)
        if primary is None or properties.get(NODE_KEYS[primary]) is None:
            raise ValueError(f"KB node has no supported identity: {node['id']}")
        key, value = NODE_KEYS[primary], properties[NODE_KEYS[primary]]
        identity = (primary, key, literal(value))
        if node["id"] in anchors or identity in identities:
            raise ValueError("Duplicate node ID or KB identity in snapshot")
        identities.add(identity)
        anchors[node["id"]] = f":{identifier(primary)} {{{identifier(key)}: {literal(value)}}}"
        labels = ":".join(identifier(label) for label in sorted(node["labels"]))
        lines.append(f"CREATE (n:{labels}) SET n = {literal(properties)};")
        if primary == "DocumentChunk" and properties.get("embedding"):
            dimensions.add(len(properties["embedding"]))
    if len(dimensions) > 1:
        raise ValueError("Mixed embedding dimensions: reimport KB before exporting")
    for edge in edges:
        if edge["source"] not in anchors or edge["target"] not in anchors:
            raise ValueError("Relationship endpoint is absent from snapshot")
        lines.append(
            f"MATCH (s{anchors[edge['source']]}), (t{anchors[edge['target']]}) "
            f"CREATE (s)-[r:{identifier(edge['type'])}]->(t) "
            f"SET r = {literal(edge['properties'])};"
        )
    if dimensions:
        dimension = dimensions.pop()
        lines.append(
            "CREATE VECTOR INDEX knowledge_chunk_embeddings IF NOT EXISTS "
            "FOR (c:DocumentChunk) ON c.embedding OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {dimension}, `vector.similarity_function`: 'cosine'}}}};"
        )
    # Validate everything before replacing an existing export.
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(output)
    return {"file": str(output), "nodes": len(nodes), "relationships": len(edges)}
