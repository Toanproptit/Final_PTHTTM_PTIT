"""Neo4j knowledge graph import and hybrid semantic/graph retrieval."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache
from time import perf_counter
from typing import Any

from .config import Settings, get_settings
from .knowledge import load_knowledge_sources, normalize
from .paths import KB, RUNTIME


class GraphUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _encoder(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise GraphUnavailable("Chưa cài sentence-transformers") from error
    return SentenceTransformer(model_name)


class KnowledgeGraphService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._driver = None

    @property
    def configured(self) -> bool:
        return self.settings.neo4j_configured

    def _get_driver(self):
        if not self.configured:
            raise GraphUnavailable("Neo4j chưa được cấu hình")
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as error:
                raise GraphUnavailable("Chưa cài neo4j driver") from error
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
                connection_timeout=5,
            )
        return self._driver

    def health(self) -> dict:
        if not self.configured:
            return {"configured": False, "ready": False, "reason": "missing_credentials"}
        try:
            driver = self._get_driver()
            driver.verify_connectivity()
            with driver.session(database=self.settings.neo4j_database) as session:
                counts = session.run(
                    "MATCH (d:SourceDocument) WITH count(d) AS documents "
                    "MATCH (c:DocumentChunk) WITH documents, count(c) AS chunks "
                    "MATCH (f:Fact) WITH documents, chunks, count(f) AS facts "
                    "OPTIONAL MATCH (c:DocumentChunk) "
                    "RETURN documents, chunks, facts, collect(DISTINCT c.index_hash) AS index_hashes"
                ).single()
            return {"configured": True, "ready": True, **dict(counts)}
        except Exception as error:
            return {"configured": True, "ready": False, "reason": type(error).__name__}

    def snapshot_knowledge(self) -> dict:
        """Read the application's graph labels, properties and internal edges."""
        with self._get_driver().session(database=self.settings.neo4j_database) as session:
            def snapshot(tx):
                nodes = [dict(row) for row in tx.run(
                    "MATCH (n) WHERE n:Entity OR n:Fact OR n:SourceDocument OR n:DocumentChunk "
                    "RETURN elementId(n) AS id, labels(n) AS labels, properties(n) AS properties"
                )]
                edges = [dict(row) for row in tx.run(
                    "MATCH (a)-[r]->(b) "
                    "WHERE (a:Entity OR a:Fact OR a:SourceDocument OR a:DocumentChunk) "
                    "AND (b:Entity OR b:Fact OR b:SourceDocument OR b:DocumentChunk) "
                    "RETURN elementId(a) AS source, elementId(b) AS target, "
                    "type(r) AS type, properties(r) AS properties"
                )]
                return {"nodes": nodes, "relationships": edges}
            return session.execute_read(snapshot)

    def backup_knowledge(self, directory: Path = RUNTIME / "kb_backups") -> Path:
        """Save the application's graph labels, properties and edges before sync."""
        payload = self.snapshot_knowledge()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ("kb-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path

    def import_knowledge(self, sync: bool = False) -> dict:
        driver = self._get_driver()
        documents, chunks, index_hash = load_knowledge_sources()
        facts = json.loads((KB / "graph_facts.json").read_text(encoding="utf-8"))
        encoder = _encoder(self.settings.embedding_model)
        vectors = encoder.encode([f"{item['title']} {item['text']}" for item in chunks], normalize_embeddings=True)
        dimension = int(vectors.shape[1])
        by_document: dict[str, list[dict[str, Any]]] = {}
        for item, vector in zip(chunks, vectors):
            item["embedding"] = [float(value) for value in vector]
            item["index_hash"] = index_hash
            by_document.setdefault(item["document_id"], []).append(item)
        # Never attach a fact to an arbitrary first chunk when its anchor is missing.
        sources = {}
        for fact in facts:
            anchor = normalize(fact["anchor"])
            sources[fact["id"]] = next((item for item in by_document.get(fact["document_id"], [])
                                       if anchor in normalize(item["text"])), None)
            if sources[fact["id"]] is None:
                raise ValueError(f"Không tìm thấy đoạn PDF chứng minh fact {fact['id']}; cập nhật graph_facts.json.")
        with driver.session(database=self.settings.neo4j_database) as session:
            for statement in [
                "CREATE CONSTRAINT source_document_id IF NOT EXISTS FOR (d:SourceDocument) REQUIRE d.id IS UNIQUE",
                "CREATE CONSTRAINT document_chunk_id IF NOT EXISTS FOR (c:DocumentChunk) REQUIRE c.id IS UNIQUE",
                "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
                "CREATE CONSTRAINT fact_id IF NOT EXISTS FOR (f:Fact) REQUIRE f.id IS UNIQUE",
            ]:
                session.run(statement).consume()
            vector_index_query = (
                "CREATE VECTOR INDEX knowledge_chunk_embeddings IF NOT EXISTS "
                "FOR (c:DocumentChunk) ON c.embedding OPTIONS {indexConfig: {"
                "`vector.dimensions`: %d, `vector.similarity_function`: 'cosine'}}"
            ) % dimension
            session.run(vector_index_query).consume()
            session.execute_write(
                self._write_knowledge, documents, chunks, facts, sources, index_hash, sync
            )
        return {"status": "completed", "documents": len(documents), "chunks": len(chunks),
                "facts": len(facts), "index_hash": index_hash, "embedding_model": self.settings.embedding_model, "dimensions": dimension}

    @staticmethod
    def _write_knowledge(tx, documents, chunks, facts, sources, index_hash, sync):
        """Commit the replacement links and optional cleanup atomically."""
        for document in documents:
            tx.run(
                "MERGE (d:SourceDocument {id:$id}) SET d.title=$title, d.publisher=$publisher, "
                "d.url=$url, d.accessed=$accessed, d.usage=$usage, d.file=$file, d.index_hash=$index_hash",
                index_hash=index_hash,
                **document,
            ).consume()
        for item in chunks:
            tx.run(
                "MATCH (d:SourceDocument {id:$document_id}) MERGE (c:DocumentChunk {id:$chunk_id}) "
                "SET c.text=$text, c.title=$title, c.publisher=$publisher, c.url=$url, "
                "c.accessed=$accessed, c.embedding=$embedding, c.page=$page, "
                "c.source_file=$source_file, c.index_hash=$index_hash MERGE (d)-[:HAS_CHUNK]->(c)",
                **item,
            ).consume()
        for fact in facts:
            source = sources[fact["id"]]
            subject_key = f"{fact['subject']['label']}:{normalize(fact['subject']['name'])}"
            object_key = f"{fact['object']['label']}:{normalize(fact['object']['name'])}"
            tx.run(
                "MERGE (f:Fact {id:$fact_id}) "
                "WITH f OPTIONAL MATCH (s:Entity)-[oldSubject:HAS_FACT]->(f) DELETE oldSubject "
                "WITH DISTINCT f OPTIONAL MATCH (f)-[oldObject:RELATES_TO]->(:Entity) DELETE oldObject "
                "WITH DISTINCT f "
                "MERGE (s:Entity {key:$subject_key}) SET s.name=$subject_name, "
                "s.normalized_name=$subject_normalized, s.kind=$subject_label "
                "MERGE (o:Entity {key:$object_key}) SET o.name=$object_name, "
                "o.normalized_name=$object_normalized, o.kind=$object_label "
                "SET f.predicate=$predicate "
                "MERGE (s)-[:HAS_FACT]->(f) MERGE (f)-[:RELATES_TO]->(o) "
                "WITH f OPTIONAL MATCH (f)-[old:SUPPORTED_BY]->() DELETE old "
                "WITH DISTINCT f MATCH (c:DocumentChunk {id:$chunk_id}) MERGE (f)-[:SUPPORTED_BY]->(c)",
                subject_key=subject_key, subject_name=fact["subject"]["name"],
                subject_normalized=normalize(fact["subject"]["name"]), subject_label=fact["subject"]["label"],
                object_key=object_key, object_name=fact["object"]["name"],
                object_normalized=normalize(fact["object"]["name"]), object_label=fact["object"]["label"],
                fact_id=fact["id"], predicate=fact["predicate"], chunk_id=source["chunk_id"],
            ).consume()
        if sync:
            # Inspect provenance before deleting old chunks and their support links.
            tx.run(
                "MATCH (f:Fact)-[:SUPPORTED_BY]->(c:DocumentChunk)<-[:HAS_CHUNK]-(d:SourceDocument) "
                "WHERE d.id IN $document_ids AND NOT f.id IN $fact_ids "
                "WITH DISTINCT f DETACH DELETE f",
                document_ids=[d["id"] for d in documents] + ["symptoms"],
                fact_ids=[f["id"] for f in facts],
            ).consume()
        # Retire chunks from previous versions of these application documents only.
        tx.run(
            "MATCH (d:SourceDocument)-[:HAS_CHUNK]->(c:DocumentChunk) "
            "WHERE d.id IN $ids AND (c.index_hash IS NULL OR c.index_hash <> $index_hash) "
            "DETACH DELETE c",
            ids=[document["id"] for document in documents] + ["symptoms"], index_hash=index_hash,
        ).consume()
        if sync:
            expected_keys = list({
                f"{fact[role]['label']}:{normalize(fact[role]['name'])}"
                for fact in facts for role in ("subject", "object")
            })
            # Keep externally linked entities/documents; delete only obsolete isolates.
            tx.run(
                "MATCH (e:Entity) WHERE e.key IS NOT NULL AND NOT e.key IN $keys "
                "AND NOT EXISTS { MATCH (e)--() } DELETE e", keys=expected_keys,
            ).consume()
            tx.run(
                "MATCH (d:SourceDocument) WHERE d.id IS NOT NULL AND NOT d.id IN $ids "
                "AND NOT EXISTS { MATCH (d)--() } DELETE d",
                ids=[d["id"] for d in documents],
            ).consume()

    def retrieve(self, question: str, top_k: int = 3, index_hash: str | None = None) -> dict:
        started = perf_counter()
        driver = self._get_driver()
        encoder = _encoder(self.settings.embedding_model)
        vector = [float(value) for value in encoder.encode([question], normalize_embeddings=True)[0]]
        terms = [term for term in re.findall(r"\w+", normalize(question)) if len(term) >= 3][:12]
        with driver.session(database=self.settings.neo4j_database) as session:
            semantic = [dict(record) for record in session.run(
                "CALL db.index.vector.queryNodes('knowledge_chunk_embeddings', $top_k, $vector) "
                "YIELD node, score WHERE $index_hash IS NULL OR node.index_hash = $index_hash "
                "RETURN node.id AS chunk_id, node.title AS title, "
                "node.publisher AS publisher, node.url AS url, node.accessed AS accessed, "
                "node.text AS text, node.page AS page, node.source_file AS source_file, score ORDER BY score DESC LIMIT $limit",
                top_k=50, limit=max(1, min(top_k, 10)), vector=vector, index_hash=index_hash,
            )]
            graph_facts = [dict(record) for record in session.run(
                "MATCH (s:Entity)-[:HAS_FACT]->(f:Fact)-[:RELATES_TO]->(o:Entity) "
                "MATCH (f)-[:SUPPORTED_BY]->(c:DocumentChunk) "
                "WHERE ($index_hash IS NULL OR c.index_hash = $index_hash) AND "
                "any(term IN $terms WHERE s.normalized_name CONTAINS term OR "
                "o.normalized_name CONTAINS term OR toLower(f.predicate) CONTAINS term) "
                "RETURN f.id AS fact_id, s.name AS subject, f.predicate AS predicate, o.name AS object, "
                "c.id AS chunk_id, c.title AS title, c.publisher AS publisher, c.url AS url, c.accessed AS accessed, "
                "c.page AS page, c.source_file AS source_file LIMIT 10", terms=terms, index_hash=index_hash,
            )]
        if index_hash and not semantic:
            raise GraphUnavailable("Neo4j chưa có chỉ mục PDF hiện tại; chạy scripts/import_knowledge_graph.py --force")
        return {"mode": "neo4j-hybrid", "semantic_evidence": semantic, "graph_facts": graph_facts,
                "duration_ms": round((perf_counter() - started) * 1000, 3)}

    def neighborhood(self, limit: int = 80) -> dict:
        """Return a small provenance-aware subgraph for the React viewer."""
        driver = self._get_driver()
        with driver.session(database=self.settings.neo4j_database) as session:
            records = [dict(record) for record in session.run(
                "MATCH (s:Entity)-[:HAS_FACT]->(f:Fact)-[:RELATES_TO]->(o:Entity) "
                "MATCH (f)-[:SUPPORTED_BY]->(c:DocumentChunk) "
                "RETURN s.key AS source_id, s.name AS source_name, s.kind AS source_kind, "
                "f.id AS fact_id, f.predicate AS predicate, o.key AS target_id, "
                "o.name AS target_name, o.kind AS target_kind, c.id AS chunk_id, "
                "c.title AS title, c.url AS url LIMIT $limit",
                limit=max(1, min(limit, 200)),
            )]
        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        for item in records:
            nodes[item["source_id"]] = {
                "id": item["source_id"], "label": item["source_name"], "kind": item["source_kind"],
            }
            nodes[item["target_id"]] = {
                "id": item["target_id"], "label": item["target_name"], "kind": item["target_kind"],
            }
            edges.append({
                "id": item["fact_id"], "source": item["source_id"], "target": item["target_id"],
                "label": item["predicate"], "chunk_id": item["chunk_id"],
                "citation": {"title": item["title"], "url": item["url"]},
            })
        return {"nodes": list(nodes.values()), "edges": edges}
