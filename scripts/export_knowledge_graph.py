"""Export the live KB to a Cypher script, or convert a saved KB JSON snapshot."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diabetes_demo.cypher_export import export_snapshot
from diabetes_demo.paths import RUNTIME


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNTIME / "kb_export.cypher")
    parser.add_argument("--snapshot", type=Path, help="Use a KB backup JSON instead of connecting to Neo4j")
    args = parser.parse_args()
    if args.snapshot:
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    else:
        from diabetes_demo.graph_knowledge import KnowledgeGraphService
        graph = KnowledgeGraphService()
        try:
            snapshot = graph.snapshot_knowledge()
        finally:
            if graph._driver is not None:
                graph._driver.close()
    print(json.dumps(export_snapshot(snapshot, args.output), ensure_ascii=False))
