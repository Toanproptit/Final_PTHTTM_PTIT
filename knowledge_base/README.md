# Knowledge Base dùng PDF

Nguồn đang chạy là 5 PDF trong `knowledge_base/pdf/`, được liệt kê trong `manifest.json`.
Các Markdown cũ được giữ để tham khảo và không còn được nạp vào RAG. PDF là tài liệu
tổng hợp do người dùng cung cấp, có danh mục tham khảo Vinmec, ADA, CDC và các nguồn
khác; không ghi nhận chúng là PDF chính thức của Vinmec.

`knowledge.read_pdf_chunks()` dùng PyMuPDF lấy chữ theo trang, bỏ header cố định và
số trang đứng riêng, chia chunk tối đa 90 từ với overlap 15 từ. Mỗi chunk giữ tên
file, số trang, tiêu đề và URL. Không dịch tự động; trang không có chữ báo lỗi yêu
cầu OCR trước khi nhập. `load_knowledge_sources()` dùng chung cho TF-IDF và Neo4j.

Tìm kiếm Anh–Việt: TF-IDF thay một số thuật ngữ tiếng Anh bằng từ tương ứng tiếng
Việt và bỏ từ chức năng tiếng Anh; đây là hỗ trợ từ khóa, không dịch toàn bộ câu.
Câu hỏi gốc luôn được gửi đến embedding đa ngôn ngữ khi Neo4j được cấu hình, kể cả
khi không khớp bộ từ khóa hoặc TF-IDF không có kết quả. Hai nhánh lấy tối đa 10
ứng viên mỗi nhánh, ghép theo reciprocal rank fusion và trả tối đa 5 đoạn.
Ngưỡng vector `minimum_semantic_score=0.75` trong `KnowledgeAgent` là giá trị khởi
đầu cần hiệu chỉnh trên bộ câu hỏi Việt–Anh thực tế; chưa có cam kết không bỏ sót.
Kết quả vector dưới ngưỡng không được dùng làm bằng chứng. Khi Neo4j lỗi, trạng
thái fallback được trả trong `retrieval_status`, nhánh từ khóa vẫn hoạt động.

API `/api/knowledge/documents/{document_id}` chỉ phục vụ PDF trong manifest.
Evidence có URL `#page=N` để mở trang tương ứng. `source_urls` ghi liên kết tham
khảo chính; danh sách tham khảo đầy đủ nằm trong PDF.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/import_knowledge_graph.py --force
.\.venv\Scripts\python.exe -m uvicorn diabetes_demo.api:app --host 127.0.0.1 --port 8000
```

Lệnh import cần Neo4j và embedding sẵn sàng. Nó thay liên kết fact, dọn chunk cũ
trong các tài liệu thuộc KB ứng dụng và không xóa toàn bộ database. Thiếu anchor
chứng minh fact trong PDF sẽ báo lỗi, không gắn fact vào đoạn bất kỳ.

Script kiểm tra fingerprint để nhập lại khi nguồn thay đổi. Graph chưa cập nhật
hoặc mất kết nối sẽ dùng fallback TF-IDF từ PDF. Khi thay tài liệu, cập nhật
manifest, rà anchors trong `graph_facts.json`, import lại và khởi động lại API.
Thay đổi facts thủ công cần import với `--force`. `kb_diabet.cypher` là demo graph
cũ; hãy dùng script Python để nhập PDF/vector cho ứng dụng.

## Đồng bộ graph cũ với bản PDF mới trong Docker

```powershell
docker compose build backend
docker compose run --rm --no-deps --entrypoint python backend scripts/import_knowledge_graph.py --sync
docker compose up -d backend
```

Chạy khi MySQL và Neo4j hiện tại đang hoạt động. Container một lần dùng entrypoint
Python để sao lưu trước khi chạy bootstrap của backend mới.

`--sync` luôn nhập lại, lưu bản sao JSON của các label KB và liên kết nội bộ vào
`/app/runtime/kb_backups/` (trên máy là `runtime/kb_backups/`) trước khi ghi dữ liệu.
Đây là snapshot dữ liệu KB, không phải backup đầy đủ database hay file Cypher.
Nếu không sao lưu được thì lệnh dừng. Tất cả thay đổi dữ liệu import được ghi
trong cùng một transaction; lỗi sẽ rollback các thay đổi đó.

Import thay các cạnh chủ thể, đối tượng và bằng chứng của mỗi fact hiện tại.
Sync dọn fact cũ có bằng chứng thuộc tài liệu KB, chunk cũ thuộc các tài liệu đó,
Entity có key không còn trong nguồn và đã mất mọi liên kết, SourceDocument có id
không còn trong manifest và đã mất mọi liên kết. Nó giữ các đỉnh có liên kết khác
để tránh xóa dữ liệu ngoài phạm vi; vì vậy database có dữ liệu khác có thể vẫn
khác tổng dự kiến. Không dùng `MATCH (n) DETACH DELETE n` hoặc xóa Docker volume.

Với đúng bộ nguồn hiện tại và không có dữ liệu khác, tổng dự kiến là 121 đỉnh
(14 Entity, 10 Fact, 5 SourceDocument, 92 DocumentChunk), 122 cạnh. Đếm lại bằng:

```cypher
MATCH (n) RETURN labels(n) AS loai_dinh, count(*) AS so_luong;
```

```cypher
MATCH ()-[r]->() RETURN type(r) AS loai_canh, count(*) AS so_luong;
```

`evaluation_questions.json` và số liệu retrieval trong `artifacts/` thuộc bộ nguồn
cũ, chưa được tính lại cho PDF. Luồng QA cơ bản chỉ truy xuất; LLM Agent có thể
dùng evidence để tạo câu trả lời. Nội dung tài liệu phục vụ nghiên cứu/demo.

## Xuất KB đang chạy thành Cypher

Build image có script mới, rồi xuất dữ liệu bằng một container đọc Neo4j:

```powershell
docker compose build backend
docker compose run --rm --no-deps --entrypoint python backend scripts/export_knowledge_graph.py
```

MySQL/Neo4j hiện tại cần đang chạy khi dùng các lệnh quản lý stack. File xuất nằm
ở `/app/runtime/kb_export.cypher` trong container, tương ứng `runtime/kb_export.cypher`
trên máy. Lệnh xuất chỉ đọc Neo4j và không cần APOC. Kết quả in số đỉnh/cạnh thực
tế của file, gồm 4 label KB, các liên kết giữa chúng, thuộc tính, nội dung chunk,
embedding và câu lệnh tạo vector index cosine. Không xuất các label ngoài KB.

Có thể chỉ định tên hoặc chuyển một bản sao JSON đã lưu mà không kết nối Neo4j:

```powershell
python scripts/export_knowledge_graph.py --snapshot runtime/kb_backups/TEN_BAN_SAO.json --output runtime/kb_from_backup.cypher
```

File Cypher là script khôi phục vào database trống, dùng `CREATE` để giữ nguyên
cả cạnh song song. Chỉ import một lần, không chạy lặp trên graph hiện hữu. Bản
xuất phản ánh database lúc đọc: hãy chạy `--sync` trước nếu muốn xuất bản đã dọn.
Script hỗ trợ các thuộc tính chuỗi, số, boolean và danh sách của KB; gặp kiểu
không hỗ trợ hoặc node thiếu khóa sẽ báo lỗi trước khi ghi đè file xuất cũ.
Đây là bản xuất dữ liệu KB và schema cần cho ứng dụng, không phải database dump
đầy đủ về tài khoản, cấu hình server hoặc mọi index khác.
