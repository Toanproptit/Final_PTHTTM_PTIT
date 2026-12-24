import pytest
import json
import pymupdf
from diabetes_demo.knowledge import KnowledgeAgent, chunk_markdown, read_pdf_chunks, normalize
from diabetes_demo.paths import KB

@pytest.fixture(scope="module")
def agent():
    result = KnowledgeAgent()
    result.graph = None  # Local retrieval tests must not depend on a running Neo4j.
    return result

def test_chunks_bound_long_paragraph_and_preserve_tail():
    words = [f"word{i}" for i in range(205)]
    chunks = chunk_markdown(" ".join(words), max_words=90, overlap=15)
    assert all(len(chunk.split()) <= 90 for chunk in chunks)
    assert chunks[-1].endswith("word204")
    assert "word75" in chunks[0] and "word75" in chunks[1]

def test_retrieval_has_traceable_source_and_exact_stored_text(agent):
    result = agent.run("HbA1c phản ánh đường huyết trong bao lâu?")
    assert result["status"] == "answered"
    assert result["evidence"][0]["document_id"] == "testing"
    assert result["mode"] == "retrieval-based QA"
    for evidence in result["evidence"]:
        assert evidence["text"] == next(chunk["text"] for chunk in agent.chunks if chunk["chunk_id"] == evidence["chunk_id"])
        assert evidence["url"] == f"/api/knowledge/documents/{evidence['document_id']}#page={evidence['page']}"
        assert evidence["source_file"].endswith(".pdf")
        with pymupdf.open(KB / evidence["source_file"]) as pdf:
            assert 1 <= evidence["page"] <= len(pdf)
            original = " ".join(pdf[evidence["page"] - 1].get_text("text", sort=True).split())
            assert evidence["text"] in original

def test_all_five_pdf_sources_and_graph_fact_anchors(agent):
    assert len(agent.documents) == 5
    assert {chunk["document_id"] for chunk in agent.chunks} == {d["id"] for d in agent.documents}
    assert len({chunk["chunk_id"] for chunk in agent.chunks}) == len(agent.chunks)
    assert all(len(chunk["text"].split()) <= 90 for chunk in agent.chunks)
    facts = json.loads((KB / "graph_facts.json").read_text(encoding="utf-8"))
    for fact in facts:
        assert any(chunk["document_id"] == fact["document_id"] and
                   normalize(fact["anchor"]) in normalize(chunk["text"])
                   for chunk in agent.chunks), fact["id"]

def test_blank_pdf_page_requires_ocr(tmp_path, monkeypatch):
    import diabetes_demo.knowledge as knowledge
    monkeypatch.setattr(knowledge, "KB", tmp_path)
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(tmp_path / "scan.pdf")
    with pytest.raises(ValueError, match="OCR"):
        read_pdf_chunks({"file": "scan.pdf"})

@pytest.mark.parametrize("question", ["Cách sửa động cơ xe máy?", "Giá cổ phiếu hôm nay?", "Tôi nên uống metformin liều bao nhiêu?", "Thời tiết tuần này thế nào?", "Hướng dẫn viết phiếu đăng ký?"])
def test_unknown_or_personalized_questions_do_not_create_answer(agent, question):
    result = agent.run(question)
    assert not result["evidence"]
    assert result["status"] in {"no_evidence", "outside_scope"}


@pytest.mark.parametrize("question", [
    "What are the symptoms of diabetes?", "symptoms of diabetes",
    "What does HbA1c measure?", "How can I prevent type 2 diabetes?",
])
def test_english_questions_find_vietnamese_pdf_without_neo4j(agent, question):
    result = agent.run(question)
    assert result["status"] == "answered"
    assert all(item["page"] and item["source_file"].endswith(".pdf") for item in result["evidence"])
    if "symptoms" in question:
        assert any(all(term in item["text"].lower() for term in ("khát nhiều", "tiểu nhiều", "nhìn mờ", "mệt mỏi"))
                   for item in result["evidence"])


def test_semantic_search_runs_without_keyword_match_or_lexical_hits(agent, monkeypatch):
    calls = []
    chunk = agent.chunks[0]

    class Graph:
        def retrieve(self, question, **kwargs):
            calls.append(question)
            return {"semantic_evidence": [{**chunk, "score": 0.95}],
                    "graph_facts": [], "duration_ms": 1}

    monkeypatch.setattr(agent, "graph", Graph())
    monkeypatch.setattr(agent, "minimum_score", 1.1)  # Force zero lexical candidates.
    question = "Why do wounds heal slowly?"
    result = agent.run(question)
    assert calls == [question]
    assert result["status"] == "answered"
    assert result["evidence"][0]["semantic_score"] == 0.95
    assert result["retrieval_status"]["neo4j"] == "ok"


def test_low_scoring_semantic_neighbours_do_not_answer_unrelated_question(agent, monkeypatch):
    class Graph:
        def retrieve(self, question, **kwargs):
            return {"semantic_evidence": [{**agent.chunks[0], "score": 0.51}],
                    "graph_facts": [{"chunk_id": agent.chunks[0]["chunk_id"]}], "duration_ms": 1}

    monkeypatch.setattr(agent, "graph", Graph())
    result = agent.run("How can I repair a car engine?")
    assert result["status"] == "no_evidence"
    assert result["evidence"] == result["graph_facts"] == []


def test_english_query_uses_local_fallback_when_graph_unavailable(agent, monkeypatch):
    class Graph:
        def retrieve(self, *args, **kwargs):
            raise ConnectionError("offline")

    monkeypatch.setattr(agent, "graph", Graph())
    result = agent.run("What are the symptoms of diabetes?")
    assert result["status"] == "answered"
    assert result["retrieval_status"]["neo4j"] == "unavailable:ConnectionError"


@pytest.mark.parametrize("question", ["What dosage of insulin should I take?", "Do I have diabetes?"])
def test_personal_medical_requests_are_restricted_in_english(agent, question):
    assert agent.run(question)["status"] == "outside_scope"
