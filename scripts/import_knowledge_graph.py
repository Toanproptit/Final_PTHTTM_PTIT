"""Create Neo4j constraints, vector index, document chunks, entities and sourced facts."""
import argparse
from pathlib import Path
import sys

# Support the documented invocation: python scripts/import_knowledge_graph.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diabetes_demo.graph_knowledge import KnowledgeGraphService
from diabetes_demo.knowledge import load_knowledge_sources

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sync", action="store_true", help="Back up KB, reimport and prune obsolete orphan entities/documents")
    args = parser.parse_args()
    graph = KnowledgeGraphService()
    health = graph.health()
    _, _, index_hash = load_knowledge_sources()
    if not (args.force or args.sync) and health.get("ready") and health.get("facts", 0) > 0 and health.get("index_hashes") == [index_hash]:
        print({"status": "already_imported", **health})
    else:
        if args.sync:
            print({"backup": str(graph.backup_knowledge())})
        print(graph.import_knowledge(sync=args.sync))
