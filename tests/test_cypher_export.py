import json

import pytest

from diabetes_demo.cypher_export import export_snapshot, literal


def snapshot():
    return {
        "nodes": [
            {"id": "document-internal-id", "labels": ["SourceDocument"],
             "properties": {"id": "overview", "title": "Đái tháo đường"}},
            {"id": "chunk-internal-id", "labels": ["DocumentChunk"],
             "properties": {"id": "overview:p1:0", "page": 1, "embedding": [0.1, -0.2],
                            "text": 'Tiếng Việt / English: "HbA1c"\nC:\\sources\\paper.pdf',
                            "a`b": "value"}},
        ],
        "relationships": [
            {"source": "document-internal-id", "target": "chunk-internal-id",
             "type": "HAS_CHUNK", "properties": {"note": "first"}},
            {"source": "document-internal-id", "target": "chunk-internal-id",
             "type": "HAS_CHUNK", "properties": {"note": "parallel"}},
        ],
    }


def test_strings_keep_unicode_quotes_backslashes_and_newlines():
    text = 'Tiếng Việt "quotes" \\ path\n\t\r ; CREATE (fake);'
    encoded = literal(text)
    assert json.loads(encoded) == text
    assert "\n" not in encoded  # Text stays inside one escaped string literal.


def test_export_keeps_embeddings_parallel_edges_and_portable_identities(tmp_path):
    output = tmp_path / "kb.cypher"
    result = export_snapshot(snapshot(), output)
    text = output.read_text(encoding="utf-8")
    assert result["nodes"] == 2 and result["relationships"] == 2
    assert literal(snapshot()["nodes"][1]["properties"]["text"]) in text
    assert "`embedding`: [0.1, -0.2]" in text
    assert "`a``b`" in text
    assert "`vector.dimensions`: 2" in text
    assert text.count("CREATE (s)-[r:") == 2
    assert "document-internal-id" not in text and "chunk-internal-id" not in text
    assert "DELETE" not in text


@pytest.mark.parametrize("problem", ["missing_endpoint", "unsupported_property", "duplicate_identity"])
def test_bad_snapshot_does_not_overwrite_previous_export(tmp_path, problem):
    output = tmp_path / "kb.cypher"
    output.write_text("previous export", encoding="utf-8")
    data = snapshot()
    if problem == "missing_endpoint":
        data["relationships"][0]["source"] = "unknown"
    elif problem == "unsupported_property":
        data["nodes"][0]["properties"]["unexpected"] = object()
    else:
        data["nodes"].append({**data["nodes"][0], "id": "another-internal-id"})
    with pytest.raises((TypeError, ValueError)):
        export_snapshot(data, output)
    assert output.read_text(encoding="utf-8") == "previous export"
