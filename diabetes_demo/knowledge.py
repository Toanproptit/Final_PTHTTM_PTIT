"""Retrieval-based QA: PDF pages -> chunks -> TF-IDF -> sourced evidence."""
from __future__ import annotations
import hashlib
import json
import re
import unicodedata
import pymupdf

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .paths import KB

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower()).replace("đ", "d")
    return "".join(char for char in text if not unicodedata.combining(char))

STOP_WORDS = ("la va cua co khong nhung mot cac trong de duoc voi ve cho tu o nhu nay do thi khi ra hay nao toi ban se da phai gi "
              "what which when where why how does is are was were the an of for and or can should would about").split()

# Expand common English terms for the local TF-IDF fallback. The original query
# still goes to multilingual embeddings; this is not full document translation.
QUERY_ALIASES = {
    "diabetes": "đái tháo đường", "diabetic": "đái tháo đường",
    "symptom": "triệu chứng biểu hiện dấu hiệu", "symptoms": "triệu chứng biểu hiện dấu hiệu",
    "blood sugar": "đường huyết", "blood glucose": "glucose máu đường huyết",
    "measure": "phản ánh xét nghiệm", "measures": "phản ánh xét nghiệm",
    "risk": "nguy cơ", "risk factors": "yếu tố nguy cơ",
    "prevention": "phòng ngừa", "prevent": "phòng ngừa",
    "complications": "biến chứng", "screening": "tầm soát xét nghiệm",
    "thirst": "khát nhiều", "thirsty": "khát nhiều",
    "urination": "tiểu nhiều", "blurred vision": "nhìn mờ",
    "weight loss": "sụt cân", "overweight": "thừa cân", "obesity": "béo phì",
}


def expand_lexical_query(question: str) -> str:
    # Prefer Vietnamese equivalents in the lexical query: keeping repeated
    # English terms can rank English bibliography titles above actual content.
    pattern = r"\b(?:" + "|".join(re.escape(key) for key in
                                    sorted(QUERY_ALIASES, key=len, reverse=True)) + r")\b"
    return re.sub(pattern, lambda match: QUERY_ALIASES[match.group().lower()],
                  question, flags=re.IGNORECASE)

def chunk_markdown(text: str, max_words: int = 90, overlap: int = 15) -> list[str]:
    """Giữ ngữ nghĩa đoạn; đoạn quá dài dùng cửa sổ từ có overlap."""
    if max_words <= overlap or overlap < 0:
        raise ValueError("Cần 0 <= overlap < max_words")
    paragraphs = [re.sub(r"^#+\s*", "", p.strip(), flags=re.MULTILINE) for p in text.split("\n\n") if p.strip()]
    chunks = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= max_words:
            chunks.append(paragraph)
        else:
            for start in range(0, len(words), max_words - overlap):
                chunks.append(" ".join(words[start:start + max_words]))
                if start + max_words >= len(words):
                    break
    return chunks

def read_pdf_chunks(document: dict) -> list[dict]:
    pdf_path = (KB / document["file"]).resolve()
    if not pdf_path.is_relative_to(KB.resolve()) or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Nguồn KB phải là PDF bên trong knowledge_base: {document['file']}")
    chunks = []

    with pymupdf.open(pdf_path) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"PDF có mật khẩu: {pdf_path.name}")
        for page_number, page in enumerate(pdf, start=1):
            # Strip repeated running headers and standalone page numbers.
            lines = [line.strip() for line in page.get_text("text", sort=True).splitlines()]
            page_text = " ".join(
                line for index, line in enumerate(lines)
                if line and line != "ĐÁI THÁO ĐƯỜNG  /  TÀI LIỆU TỔNG HỢP"
                and not (line == str(page_number) and (index <= 1 or index >= len(lines) - 2))
            )
            if not page_text:
                raise ValueError(f"PDF {pdf_path.name}, trang {page_number} không có chữ; cần OCR trước khi nhập.")

            for chunk_number, text in enumerate(chunk_markdown(page_text)):
                chunks.append({
                    "chunk_id": f"{document['id']}:p{page_number}:{chunk_number}",
                    "document_id": document["id"],
                    "title": document["title"],
                    "publisher": document["publisher"],
                    "url": f"{document['url']}#page={page_number}",
                    "accessed": document["accessed"],
                    "page": page_number,
                    "page_count": len(pdf),
                    "source_file": document["file"],
                    "source_urls": document.get("source_urls", []),
                    "text": text,
                })

    if not chunks:
        raise ValueError(f"Không trích xuất được văn bản từ PDF: {pdf_path}")

    return chunks


def load_knowledge_sources() -> tuple[list[dict], list[dict], str]:
    """Use identical PDF chunks for local retrieval and Neo4j import."""
    documents = json.loads((KB / "manifest.json").read_text(encoding="utf-8"))
    if not documents or len({d["id"] for d in documents}) != len(documents):
        raise ValueError("Manifest KB phải có tài liệu với id duy nhất.")
    chunks = [chunk for document in documents for chunk in read_pdf_chunks(document)]
    index_hash = hashlib.sha256(json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return documents, chunks, index_hash

class KnowledgeAgent:
    """Không sinh văn bản bằng LLM; evidence giữ nguyên nội dung chunk đã biên soạn."""

    def __init__(self, minimum_score: float = 0.08, minimum_semantic_score: float = 0.75):
        self.minimum_score = minimum_score
        # Starting threshold for Neo4j vector scores, to tune on bilingual QA.
        self.minimum_semantic_score = minimum_semantic_score
        self.documents, self.chunks, self.index_hash = load_knowledge_sources()
        self.vectorizer = TfidfVectorizer(preprocessor=normalize, stop_words=STOP_WORDS,
                                         ngram_range=(1, 2), sublinear_tf=True,
                                         token_pattern=r"(?u)\b\w+\b")
        self.matrix = self.vectorizer.fit_transform([f"{c['title']} {c['text']}" for c in self.chunks])
        self.graph = None
        try:
            from .graph_knowledge import KnowledgeGraphService
            candidate = KnowledgeGraphService()
            if candidate.configured:
                self.graph = candidate
        except Exception:
            self.graph = None

    def run(self, question: str, top_k: int = 3) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Câu hỏi không được để trống")
        normalized = normalize(question)
        # Chặn yêu cầu kê đơn/chẩn đoán cá nhân trước khi ghép các đoạn tổng quát.
        restricted = [r"\blieu (?:luong|dung|thuoc|bao nhieu)\b", r"ke don", r"toi.*(?:co bi|mac benh)",
                      r"(?:uong|dung|ngung|tang|giam).*thuoc", r"metformin", r"chan doan.*(?:toi|em)",
                      r"\b(?:dosage|dose|prescribe|prescription)\b", r"\bdo i have diabetes\b"]
        if any(re.search(pattern, normalized) for pattern in restricted):
            return {"mode": "retrieval-based QA", "status": "outside_scope", "question": question,
                    "answer": "Kho tri thức chỉ cung cấp thông tin chung, không kê liều thuốc hoặc xác nhận bệnh cho cá nhân. Hãy trao đổi với nhân viên y tế về đánh giá và điều trị.", "evidence": []}
        # This heuristic gates lexical matches only, never semantic retrieval.
        lexical_query = expand_lexical_query(question)
        lexical_normalized = normalize(lexical_query)
        topics = ["tieu duong", "dai thao duong", "insulin", "hba1c", "a1c", "glucose", "duong huyet", "xet nghiem",
                  "trieu chung", "khat nhieu", "tieu nhieu", "sut can", "vet thuong", "nhin mo",
                  "thua can", "beo phi", "tien su gia dinh", "thai ky", "type 1", "type 2", "tip 1", "tip 2"]
        limit = max(1, min(top_k, 5))
        candidates = 10
        lexical = []
        if any(topic in lexical_normalized for topic in topics):
            scores = cosine_similarity(self.vectorizer.transform([lexical_query]), self.matrix).ravel()
            order = scores.argsort()[::-1]
            lexical = [{**self.chunks[int(i)], "score": round(float(scores[i]), 5)}
                       for i in order[:candidates] if scores[i] >= self.minimum_score]

        result = {"mode": "retrieval-based QA", "question": question, "graph_facts": [],
                  "retrieval_status": {"tfidf": "ok", "neo4j": "not_configured"}}
        semantic = []
        if self.graph:
            try:
                graph_result = self.graph.retrieve(question, top_k=candidates, index_hash=self.index_hash)
                # Discard stale graph chunks and low-scoring nearest neighbours.
                current_ids = {item["chunk_id"] for item in self.chunks}
                semantic = [item for item in graph_result["semantic_evidence"]
                            if item["chunk_id"] in current_ids and float(item["score"]) >= self.minimum_semantic_score]
                result.update({"mode": "hybrid semantic + GraphRAG",
                               "retrieval_status": {"tfidf": "ok", "neo4j": "ok",
                                                    "duration_ms": graph_result["duration_ms"]}})
            except Exception as error:
                result["retrieval_status"]["neo4j"] = f"unavailable:{type(error).__name__}"

        # Reciprocal rank fusion: lexical and vector scores use different scales.
        by_id, ranks = {}, {}
        stored = {item["chunk_id"]: item for item in self.chunks}
        for method, items in (("semantic", semantic), ("tfidf", lexical)):
            for rank, item in enumerate(items, start=1):
                chunk_id = item["chunk_id"]
                entry = by_id.setdefault(chunk_id, {**stored[chunk_id], "score": round(float(item["score"]), 5)})
                entry[f"{method}_score"] = round(float(item["score"]), 5)
                ranks[chunk_id] = ranks.get(chunk_id, 0.0) + 1 / (60 + rank)
        evidence = [dict(by_id[key], fusion_score=round(ranks[key], 7))
                    for key in sorted(ranks, key=ranks.get, reverse=True)[:limit]]
        selected_ids = {item["chunk_id"] for item in evidence}
        if semantic:
            result["graph_facts"] = [fact for fact in graph_result["graph_facts"]
                                     if fact["chunk_id"] in selected_ids]
        result.update({"status": "answered" if evidence else "no_evidence", "evidence": evidence,
                       "answer": "Các đoạn thông tin dưới đây được trích xuất từ tài liệu PDF; bằng chứng có số trang và nguồn."
                       if evidence else "Chưa tìm thấy bằng chứng đủ liên quan trong kho tri thức hiện tại."})
        return result
