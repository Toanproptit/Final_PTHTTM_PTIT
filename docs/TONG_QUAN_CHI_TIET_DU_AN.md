# Diabetes Agent Lab

## Tổng quan chi tiết dự án hệ đa tác tử cho bài toán phân loại dữ liệu tiểu đường

**Phạm vi tài liệu.** Bản tổng hợp này mô tả mã nguồn hiện có, cấu hình mẫu, kết quả đã lưu và kết quả kiểm thử cục bộ chạy lại. Có thể dùng làm tài liệu đọc mã, chuẩn bị demo hoặc trình bày đồ án. Các số liệu phân loại và Q-learning lấy từ artifact trong repository, còn các kết quả truy xuất cũ được ghi riêng theo phiên bản nguồn.

## 1. Dự án giải quyết bài toán gì?

**Diabetes Agent Lab** là ứng dụng web nghiên cứu bằng tiếng Việt. Người dùng có thể nhập hồ sơ giả định để xem mô hình phân loại nhãn `diabetes` trong một bộ dữ liệu Kaggle, đặt câu hỏi tổng quát để tìm bằng chứng trong tài liệu PDF, hoặc xem lại cách các tác tử phối hợp cho từng yêu cầu.

| Mục tiêu | Dự án thực hiện như thế nào |
| --- | --- |
| Phân loại dữ liệu dạng bảng | Huấn luyện MLP PyTorch, đối chiếu với Logistic Regression và baseline luôn chọn lớp đa số. |
| Tổ chức xử lý theo tác tử | LangGraph điều phối kiểm tra miền đầu vào, luật cảnh báo, suy luận, truy xuất và giải thích. |
| Hỏi đáp có bằng chứng | Trả về đoạn trích từ PDF, tên tài liệu và liên kết mở đúng trang. |
| Minh họa LLM gọi công cụ | LangChain kết nối OpenRouter. Mô hình chọn trong danh sách công cụ đã đăng ký ở backend. |
| Theo dõi và tái lập | Ghi trace, lịch sử, kết quả dự đoán và các artifact CSV, JSON, PNG phục vụ đối chiếu. |
| Kế thừa bài AGENT02 | Chạy Q-learning trong môi trường hai cửa hàng cạnh tranh bằng quyết định giảm giá. |

Nhãn `diabetes = 0` hoặc `diabetes = 1` là nhãn của bộ dữ liệu. Điểm sigmoid chỉ có ý nghĩa trong bài toán phân loại nghiên cứu này. Hồ sơ có sẵn HbA1c và glucose, dữ liệu thiếu mô tả đầy đủ về nguồn gốc và cách tạo nhãn, và hệ thống chưa được đánh giá trên quần thể độc lập. Phạm vi sử dụng là học tập và demo với hồ sơ giả định.

Nguồn trong dự án [README](../README.md), [yêu cầu ban đầu](01_REQUIREMENTS.md), [hợp đồng đầu vào](../diabetes_demo/schema.py).

## 2. Kiến trúc tổng thể

```mermaid
flowchart LR
    U[Người dùng] --> UI[React và Vite]
    UI --> API[FastAPI]
    API --> LG[LangGraph phân loại hồ sơ]
    API --> QA[KnowledgeAgent]
    API --> LC[LangChain và OpenRouter]
    LC -->|Tool phân loại| LG
    LC -->|Tool tri thức| QA
    LC -->|Tool đọc kết quả| A[Artifact thực nghiệm]
    LG --> M[MLP và Logistic Regression]
    LG -->|Khi cần bằng chứng| QA
    QA --> P[PDF và chỉ mục TF-IDF cục bộ]
    QA -->|Khi được cấu hình| N[Neo4j và chỉ mục vector]
    API --> S[MySQL hoặc SQLite]
    API --> A
```

| Tầng | Thành phần | Trách nhiệm |
| --- | --- | --- |
| Giao diện | React, Vite, Lucide | Form tiếng Việt, hiển thị score, PDF evidence, chat, workflow và biểu đồ. |
| API và kiểm tra dữ liệu | FastAPI, Uvicorn, Pydantic | Phục vụ giao diện cùng địa chỉ với API, kiểm tra cấu trúc request, nạp các dịch vụ khi khởi động. |
| Điều phối hồ sơ | LangGraph, `OrchestratorAgent`, `AgentState` | Chạy các node theo điều kiện, giữ trạng thái dùng chung, ghi lý do chọn hoặc bỏ qua agent. |
| Máy học | pandas, NumPy, scikit-learn, PyTorch | Chuẩn bị dữ liệu, chia nhóm, huấn luyện, đánh giá và chạy suy luận trên CPU. |
| Truy xuất | PyMuPDF, TF-IDF, Sentence Transformers, Neo4j | Trích văn bản theo trang, tìm đoạn bằng từ khóa và vector, liên kết fact với tài liệu gốc. |
| LLM tùy chọn | LangChain `ChatOpenRouter`, `StructuredTool` | Gửi hội thoại đến OpenRouter, thực thi công cụ được phép và ghi audit. |
| Lưu trữ quan hệ | SQLAlchemy, Alembic, MySQL, SQLite | Quản lý dữ liệu huấn luyện và lịch sử thực thi. |
| Thực nghiệm và triển khai | pytest, Matplotlib, Docker Compose | Kiểm thử, vẽ biểu đồ, khởi động backend cùng các dịch vụ dữ liệu. |

FastAPI phục vụ bundle từ `web/`. Nguồn React nằm trong `frontend/`. `index.html` ở thư mục gốc là demo JavaScript của bài AGENT02, mở qua `/legacy-demo` khi chạy FastAPI. Khi Docker khởi động, backend dùng MySQL và Neo4j. Chế độ cục bộ có thể chạy SQLite và truy xuất PDF bằng TF-IDF.

Nguồn trong dự án [FastAPI](../diabetes_demo/api.py), [giao diện React](../frontend/src/App.jsx), [Vite](../vite.config.js), [Docker Compose](../compose.yaml).

## 3. Dữ liệu và quy trình chuẩn bị

### 3.1. Nguồn và đặc trưng

Bộ dữ liệu hiện dùng là **Diabetes Clinical Dataset (100k rows)**, Kaggle ID `ziya07/diabetes-clinical-dataset100k-rows`, có 100.000 dòng và 17 cột trong CSV gốc. Metadata lưu trong repository ghi giấy phép CC0. Nhà cung cấp chưa mô tả đầy đủ quy trình thu thập, mã định danh bệnh nhân hay cách sinh nhãn, nên hiện chưa xác minh được dữ liệu là hồ sơ thật hay dữ liệu tổng hợp. Kết quả thử UCI trước đó nằm trong `artifacts/archive_uci/`. Bảng kết quả bên dưới lấy từ Kaggle.

| Biến | Kiểu | Ý nghĩa trong ứng dụng |
| --- | --- | --- |
| `age` | Số | Tuổi, cho phép số thập phân. |
| `gender` | Danh mục | `Female`, `Male`, `Other` như ghi trong dataset. |
| `hypertension` | Boolean | Cờ tiền sử tăng huyết áp. |
| `heart_disease` | Boolean | Cờ tiền sử bệnh tim. |
| `smoking_history` | Danh mục | `No Info`, `current`, `ever`, `former`, `never`, `not current`. |
| `bmi` | Số | Giá trị BMI theo đơn vị hiển thị của form. |
| `hba1c_level` | Số | Chuẩn hóa tên cột gốc `hbA1c_level`. |
| `blood_glucose_level` | Số | Giá trị glucose theo đơn vị hiển thị của form. |
| `diabetes` → `target` | Nhãn nhị phân | Biến mục tiêu `0/1`, dùng khi huấn luyện và đánh giá. |

Pipeline lấy tám đặc trưng có cấu trúc. Các cột `clinical_notes`, `year`, `location` và năm cột `race:*` bị loại khỏi tập đặc trưng. `No Info` được giữ thành một nhóm riêng vì thiếu thông tin và khai báo chưa từng hút thuốc là hai giá trị khác nhau trong dữ liệu. Tập sạch chỉ có 18 bản ghi mang giá trị `Other`, nên kết quả tổng thể chưa đủ để suy diễn hiệu suất của nhóm này.

### 3.2. Làm sạch, chia tập và biến đổi

1. Mã đọc CSV đổi tên các cột cần thiết, kiểm tra hợp đồng đặc trưng và tạo số thứ tự dòng nguồn để đối chiếu.
2. Giữ một dòng cho mỗi tổ hợp **tám đặc trưng và nhãn**. Loại 3.854 dòng trùng theo tiêu chí này, còn 96.146 dòng. Artifact cũng ghi 14 dòng trùng theo toàn bộ các cột gốc, là một cách đếm với tiêu chí khác.
3. Tạo mã nhóm chỉ dựa trên tám đặc trưng. Có 96.055 nhóm và 91 nhóm chứa cả hai nhãn. Các nhãn mâu thuẫn được giữ, nhưng mọi dòng thuộc một nhóm phải ở cùng một tập.
4. Chia bằng `StratifiedGroupKFold`, seed chính `42`. Vòng ngoài dùng 5 fold để giữ khoảng 20% làm test. Vòng trong dùng 4 fold trên phần còn lại, với seed `43`, để chia train và validation. Chiến lược giữ các nhóm tách biệt đồng thời cố gắng duy trì tỷ lệ nhãn.
5. Fit bộ tiền xử lý trên train. Nhánh số và cờ nhị phân dùng median imputer và `StandardScaler`. Nhánh danh mục dùng one-hot với 3 giá trị giới tính và 6 giá trị lịch sử hút thuốc. Vector kết quả có **15 chiều**, gồm 6 chiều số/nhị phân và 9 chiều one-hot.
6. Dùng cùng bộ biến đổi cho validation, test và hồ sơ qua API. Validation dùng chọn checkpoint, test dùng báo cáo kết quả cuối.

| Tập | Số dòng | Nhãn `0` | Nhãn `1` |
| --- | ---: | ---: | ---: |
| Train | 57.688 | 52.598 | 5.090 |
| Validation | 19.229 | 17.533 | 1.696 |
| Test | 19.229 | 17.533 | 1.696 |
| **Tổng** | **96.146** | **87.664** | **8.482** |

Chia theo nhóm giúp tránh để cùng một bộ đặc trưng xuất hiện ở nhiều tập. Dataset thiếu mã bệnh nhân nên chỉ có thể kiểm tra theo nhóm đặc trưng đã chọn. Trong Docker, script nhập lưu bản dữ liệu sạch cùng hash và metadata vào MySQL. Pipeline có thể huấn luyện từ CSV hoặc đọc bộ dữ liệu đã nhập từ database.

Nguồn trong dự án [manifest dữ liệu](../data/source_manifest.json), [pipeline dữ liệu](../diabetes_demo/data.py), [nhập và đọc dữ liệu quan hệ](../diabetes_demo/dataset_repository.py), [metadata huấn luyện](../artifacts/ml/evaluation.json).

## 4. Máy học và kết quả thực nghiệm

### 4.1. MLP và các mốc so sánh

MLP nhận 15 giá trị đã biến đổi. Lớp ẩn đầu có 16 nút với ReLU và dropout `0.1`. Lớp ẩn thứ hai có 8 nút với ReLU. Lớp cuối xuất một logit. Lúc train, `BCEWithLogitsLoss` tính loss trực tiếp trên logit. Lúc suy luận, `torch.sigmoid` đổi logit thành score và dùng ngưỡng kỹ thuật `0.5` để chọn nhãn. Cấu hình huấn luyện dùng Adam với learning rate `0.001`, weight decay `0.0001` và batch size `512`. Artifact ghi checkpoint tốt nhất theo loss validation ở epoch `78` trong `90` epoch đã chạy.

Logistic Regression là mốc so sánh tuyến tính, dùng cùng cách tiền xử lý và chia tập. Majority baseline luôn dự đoán lớp phổ biến nhất trong tập train. Giao diện dự đoán hiển thị score MLP và điểm đối chiếu Logistic Regression. Lúc khởi động, backend nạp các tệp mô hình đã lưu nếu đầy đủ và đúng danh sách feature. Huấn luyện được thực hiện qua lệnh riêng.

### 4.2. Chỉ số trên test Kaggle

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 97,01% | 100,00% | 66,16% | 79,63% | 97,65% | 87,76% | 0,02441 |
| Logistic Regression | 95,87% | 87,14% | 62,32% | 72,67% | 96,19% | 81,89% | 0,03284 |
| Majority baseline | 91,18% | 0,00% | 0,00% | 0,00% | 50,00% | 8,82% | 0,08820 |

| Mô hình | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| MLP | 17.533 | 0 | 574 | 1.122 |
| Logistic Regression | 17.377 | 156 | 639 | 1.057 |
| Majority baseline | 17.533 | 0 | 1.696 | 0 |

- **Accuracy** tính tỷ lệ dự đoán đúng trên toàn bộ 19.229 dòng. Vì lớp `0` chiếm 91,18% test, chỉ số này cần đọc cùng Recall và F1.
- **Precision** trả lời trong số các mẫu mô hình gán nhãn `1`, bao nhiêu thực sự có nhãn `1`. MLP đạt 100% trên split này vì có 1.122 TP và 0 FP.
- **Recall** trả lời trong số các mẫu thật sự có nhãn `1`, mô hình nhận ra bao nhiêu. MLP nhận ra 1.122 trên 1.696 mẫu và bỏ sót 574 mẫu, tương đương Recall 66,16%.
- **F1** kết hợp Precision và Recall. **ROC-AUC** và **AP** tổng hợp khả năng xếp hạng theo score từ các góc nhìn khác nhau. **Brier** là trung bình sai số bình phương giữa score và nhãn. Để diễn giải score như xác suất cần đánh giá hiệu chuẩn riêng.

Số liệu trên sử dụng một lần chia nhóm có seed cố định. MLP cao hơn Logistic Regression ở các chỉ số bảng trên trong lần đánh giá này. Dự án chưa có external validation, đánh giá đầy đủ theo nhóm hay dữ liệu theo dõi dọc để suy ra hiệu suất ngoài Kaggle.

Nguồn trong dự án [MLP](../diabetes_demo/model.py), [huấn luyện](../diabetes_demo/train.py), [bảng chỉ số](../artifacts/ml/model_comparison.csv), [ma trận nhầm lẫn](../artifacts/ml/confusion_matrices.png), [đường ROC](../artifacts/ml/roc_curves.png), [training loss](../artifacts/ml/training_loss.png).

## 5. Luồng hồ sơ qua LangGraph

```mermaid
flowchart TD
    I[POST /api/predict] --> P{Hợp lệ theo Pydantic?}
    P -->|Sai cấu trúc hoặc giá trị| E[HTTP 422]
    P -->|Hợp lệ| V[ValidationAgent]
    V --> S[SafetyAgent]
    S --> D{Trong miền dữ liệu train?}
    D -->|Có| M[PredictionAgent]
    D -->|Không| X[Bỏ qua inference và ghi lý do]
    M --> K{Cần bằng chứng?}
    X --> K
    K -->|Cảnh báo hoặc nhãn 1| R[KnowledgeAgent]
    K -->|Không có điều kiện kích hoạt| N[Bỏ qua retrieval và ghi lý do]
    R --> F[ExplanationAgent]
    N --> F
    F --> A[Lưu kết quả và trace rồi trả JSON]
```

| Tác tử hoặc bước | Input và hành vi | Output |
| --- | --- | --- |
| Pydantic | Kiểm tra đủ tám trường, kiểu nghiêm ngặt, danh mục, giới hạn phần mềm và giá trị hữu hạn. | Từ chối request sai trước khi chạy graph. |
| `ValidationAgent` | So biến số với các khoảng dùng cho suy luận từ artifact và nhận diện giá trị danh mục cần chú thích. | Trạng thái trong/ngoài miền, tên biến ngoài miền, cảnh báo và điều kiện người dùng khai báo. |
| `SafetyAgent` | Luôn chạy trước nhánh inference. Dùng các luật HbA1c/glucose được cài trong code, cùng nguồn tham chiếu. | `routine`, `follow_up`, `clinical_review` hoặc `urgent_review`, mã luật, thông điệp và cờ `requires_knowledge`. |
| `PredictionAgent` | Dùng bộ tiền xử lý đã fit, MLP và Logistic Regression. | Score, nhãn dataset, ngưỡng, điểm Logistic Regression và thông tin phiên bản artifact nếu có. |
| `KnowledgeAgent` | Được gọi khi safety yêu cầu bằng chứng **hoặc** MLP trả nhãn `1`. Graph dùng một câu hỏi tổng quát được định nghĩa sẵn. | Trạng thái truy xuất, đoạn trích, nguồn và fact liên quan khi có. |
| `ExplanationAgent` | Tổng hợp dự đoán, validation, safety và evidence, kể cả khi một nhánh bị bỏ qua. | Phần giải thích theo mẫu, các cảnh báo, nguồn và giới hạn sử dụng. |

- Một hồ sơ đúng kiểu nhưng có tuổi `100` có thể qua schema, rồi nhận `outside_domain` và `prediction: null` vì artifact hiện tại chỉ quan sát tuổi đến `80`. Safety vẫn được chạy. Khi safety kích hoạt truy xuất, graph vẫn có thể lấy nguồn dù không chấm điểm hồ sơ.
- Một hồ sơ trong miền, có nhãn `0` và safety `routine`, vẫn có phần giải thích và trace. Bước truy xuất được đánh dấu bỏ qua.
- Khi hồ sơ trong miền đi đến bước suy luận mà artifact cần thiết còn thiếu, API trả `503`. Trace ghi bước chạy, trạng thái, lý do routing, dữ liệu vào/ra và thời gian. `AGENT_MAX_STEPS` giới hạn số bước gọi trong cấu hình.

`AgentState` giữ mã yêu cầu, loại yêu cầu và mục đích xử lý, kết quả từng tác tử, trích dẫn, lỗi, trace và quyết định routing. `OrchestratorAgent` tạo `run_id`, chạy graph, trả kết quả và lưu lịch sử. Tab Workflow đọc dữ liệu này từ backend. Phần giải thích trình bày nhãn, cảnh báo và bằng chứng. Mã hiện tại chưa tính mức đóng góp riêng của từng đặc trưng bằng SHAP hoặc phương pháp tương tự.

Nguồn trong dự án [state graph](../diabetes_demo/langgraph_workflow.py), [trạng thái dùng chung](../diabetes_demo/agent_state.py), [các tác tử](../diabetes_demo/agents.py), [điều phối và audit](../diabetes_demo/orchestrator.py).

## 6. Kho tri thức PDF và GraphRAG

### 6.1. Tài liệu, chunk và nguồn

Bản hiện tại đọc năm PDF tổng hợp do người dùng cung cấp. Các chủ đề lần lượt là tổng quan và triệu chứng, yếu tố nguy cơ, xét nghiệm và chẩn đoán, phòng ngừa típ 2, cùng biến chứng. Tài liệu có danh mục tham khảo gồm Vinmec, ADA, CDC và các nguồn khác. Manifest nêu tệp nào được nạp và lưu liên kết tham khảo. Các tệp Markdown cũ vẫn có trong repository để đọc phiên bản tri thức ban đầu.

`read_pdf_chunks()` lấy chữ từng trang bằng PyMuPDF, bỏ dòng header/số trang theo quy tắc của mã và chia đoạn tối đa 90 từ với phần chồng lấn 15 từ. Mỗi đoạn mang ID tài liệu, ID đoạn, tên file, số trang và URL. Với trang thiếu lớp chữ, pipeline báo cần OCR trước khi nạp. Endpoint tài liệu tra `document_id` qua manifest và chỉ cung cấp PDF hợp lệ trong thư mục tri thức. URL `#page=N` trỏ đến trang chứng cứ.

### 6.2. Tìm thông tin theo từ khóa, ngữ nghĩa và graph

1. **Kiểm tra phạm vi.** Các mẫu truy vấn về liều thuốc hoặc yêu cầu chẩn đoán cá nhân có thể bị đánh dấu `outside_scope`. Đây là tập luật theo mẫu câu.
2. **TF-IDF.** Chuẩn hóa văn bản và một số từ đồng nghĩa Anh–Việt, kiểm tra từ khóa chủ đề, tạo unigram/bigram và dùng cosine similarity. Ngưỡng hiện tại là `0.08`.
3. **Neo4j vector search.** Khi Neo4j được cấu hình, nhánh ngữ nghĩa nhận câu gốc ngay cả khi nhánh từ khóa rỗng. Embedding mặc định là `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Mã kiểm tra fingerprint của nguồn, đối chiếu ID với PDF hiện hành và loại điểm vector dưới ngưỡng `0.75`.
4. **Hợp nhất theo thứ hạng.** Mỗi nhánh đưa tối đa 10 ứng viên đến bước kết hợp. Reciprocal Rank Fusion cộng `1 / (60 + hạng)` cho mỗi kênh có đoạn tương ứng. Mặc định trả 3 đoạn và giới hạn tối đa 5. Các fact đi kèm được lọc theo các đoạn chứng cứ đã chọn.
5. **Trả bằng chứng.** `answered` có đoạn phù hợp. `no_evidence` biểu thị chưa thấy đoạn đủ liên quan. Khi Neo4j gặp lỗi, TF-IDF vẫn có thể trả kết quả, và `retrieval_status` ghi trạng thái của nhánh Neo4j.

```text
(:SourceDocument)-[:HAS_CHUNK]->(:DocumentChunk)
(:Entity)-[:HAS_FACT]->(:Fact)-[:RELATES_TO]->(:Entity)
(:Fact)-[:SUPPORTED_BY]->(:DocumentChunk)
```

Vector index `knowledge_chunk_embeddings` lưu embedding của các đoạn PDF. Các fact được khai báo trong `graph_facts.json` và gắn với đoạn có văn bản chứng minh. Tài liệu kho tri thức ghi quy mô dự kiến của bộ nguồn hiện tại khi nạp vào database trống là **121 đỉnh** gồm 14 `Entity`, 10 `Fact`, 5 `SourceDocument`, 92 `DocumentChunk` và **122 cạnh**. Đây là quy mô kỳ vọng theo bộ nguồn, không phải số đếm từ một Neo4j đang chạy trong lần rà soát này.

Script nhập kiểm tra fingerprint để tránh nạp lại khi nguồn không đổi. Chế độ `--sync` tạo snapshot JSON trước khi cập nhật dữ liệu kho tri thức. Script xuất riêng có thể tạo Cypher từ Neo4j hoặc snapshot JSON. Phiên bản Cypher cũ trong `knowledge_base/` được giữ làm tài liệu lịch sử.

Nguồn trong dự án [hướng dẫn kho tri thức](../knowledge_base/README.md), [manifest PDF](../knowledge_base/manifest.json), [fact và anchor](../knowledge_base/graph_facts.json), [retrieval](../diabetes_demo/knowledge.py), [Neo4j](../diabetes_demo/graph_knowledge.py), [xuất Cypher](../scripts/export_knowledge_graph.py).

## 7. LLM Agent và giải thích qua OpenRouter

Ứng dụng có hai luồng sử dụng LLM. Chat thường nhận câu hỏi tự do và để mô hình chọn công cụ. Giải thích từ kết quả dự đoán bắt đầu từ `run_id` đã lưu và do backend chủ động lấy evidence cho luồng đó. Tính năng này cần cấu hình `OPENROUTER_API_KEY` và model có hỗ trợ tool calling cho chat. Khóa được đọc ở backend.

| Tool LangChain | Tham số | Kết quả |
| --- | --- | --- |
| `search_health_knowledge` | Câu hỏi | Truy xuất từ kho PDF, trả bằng chứng và thông tin về chế độ tìm kiếm. |
| `run_research_prediction` | Hồ sơ giả định có đủ tám trường | Gọi lại workflow LangGraph, trả score, nhãn, safety và giới hạn. |
| `get_experiment_summary` | Không cần trường hồ sơ | Đọc artifact đánh giá ML và workflow. |

Ở luồng chat, backend nạp lịch sử theo `conversation_id` nếu có, thêm câu hiện tại, rồi gọi `ChatOpenRouter` với các tool đã bind. Khi mô hình yêu cầu tool, backend đối chiếu tên với danh sách cho phép, kiểm tra tham số theo schema, gọi hàm cục bộ và đưa kết quả về mô hình dưới dạng `ToolMessage`. Có thể có nhiều tool trong một lượt. Số vòng được tính từ `AGENT_MAX_STEPS`, giới hạn từ 1 đến 8 và mặc định là 6 vòng gọi mô hình. Yêu cầu gọi tool ở vòng cuối được đánh dấu bỏ qua vì đã chạm giới hạn. Backend lưu tin nhắn, tên tool, tham số, trạng thái và tóm tắt kết quả cho audit.

Với `/api/agent/advice`, backend đọc kết quả đã lưu, truy xuất PDF, rồi đưa hồ sơ tóm tắt, kết quả mô hình, safety và bằng chứng vào lời nhắc để sinh giải thích có nguồn. Nếu chưa có bằng chứng thì luồng trả `no_evidence`. Các dữ liệu dùng làm ngữ cảnh được gửi qua OpenRouter khi gọi model, vì vậy demo tính năng này bằng hồ sơ giả định. Tab Kho tri thức gọi `/api/ask`, trả evidence trực tiếp và có thể sử dụng khi chưa cấu hình OpenRouter.

Nguồn trong dự án [hướng dẫn OpenRouter](LLM_AGENT_SETUP.md), [danh sách tool](../diabetes_demo/langchain_tools.py), [vòng lặp chat và giải thích](../diabetes_demo/llm_agent.py).

## 8. Lưu trữ và khả năng kiểm tra lại

| Nhóm bảng | Dữ liệu lưu |
| --- | --- |
| `datasets`, `dataset_versions`, `dataset_records`, `data_import_jobs` | Mã dataset, phiên bản hash, metadata nguồn, bản ghi chuẩn hóa, trạng thái nhập và số dòng. |
| `training_runs`, `model_versions`, `evaluation_metrics` | Cấu hình train, phiên bản model, đường dẫn checkpoint, hash và metric khi pipeline chạy từ nguồn database. |
| `agent_executions`, `agent_steps` | ID lần chạy, loại yêu cầu, input/output, kết quả và các bước audit. |
| `prediction_records` | Hồ sơ, nhãn, score MLP, threshold và phiên bản model. Score Logistic Regression nằm trong JSON kết quả của lần chạy. |
| `agent_messages`, `tool_calls`, `retrieval_logs` | Tin nhắn, thao tác công cụ, tham số, kết quả tóm tắt và log truy xuất. |

MySQL giữ dữ liệu dạng bảng và audit khi chạy Compose. SQLite dùng cùng lớp truy cập dữ liệu cho demo/test cục bộ. Neo4j giữ cấu trúc tri thức, còn model weights, bộ biến đổi, CSV, JSON và ảnh thực nghiệm nằm trong `artifacts/`. Alembic quản lý schema MySQL. Script migrate có thể sao lưu lịch sử SQLite cũ rồi nhập sang MySQL khi có dữ liệu cần chuyển.

Nút xóa lịch sử gọi `DELETE /api/history`, bắt đầu từ các bản ghi `agent_executions`. Nhiều bảng con dùng khóa ngoại `ON DELETE CASCADE`. `retrieval_logs` dùng `ON DELETE SET NULL`, nên log truy xuất có thể được giữ lại sau khi mất liên kết đến lần chạy. Các route lịch sử hiện dành cho bản demo và chưa có xác thực người dùng ở tầng API.

Nguồn trong dự án [schema database](../diabetes_demo/database.py), [lưu trữ lịch sử](../diabetes_demo/storage.py), [migrations](../migrations/versions/), [chuyển SQLite sang MySQL](../scripts/migrate_sqlite_to_mysql.py).

## 9. Giao diện và API

| Mục trên giao diện | Nội dung |
| --- | --- |
| Tổng quan | Dataset, mô hình, kiến trúc, trạng thái backend và đường dẫn nhanh. |
| Dự đoán nghiên cứu | Điền hồ sơ giả định, chạy workflow, xem score, nhãn, safety và evidence. |
| Kho tri thức | Câu hỏi mẫu, bằng chứng hiển thị theo tài liệu và trang PDF. |
| LLM Agent | Chat, lịch sử hội thoại, công cụ đã gọi và giải thích kết quả dự đoán đã lưu. |
| Workflow | Danh sách lần chạy, dữ liệu vào/ra, thời gian và quyết định điều phối. |
| Thực nghiệm | Bảng ML, biểu đồ, kết quả Q-learning, retrieval và workflow từ artifact. |

| Route | Phương thức | Chức năng |
| --- | --- | --- |
| `/`, `/legacy-demo`, `/docs` | GET | Giao diện chính, demo thương mại cũ và Swagger UI. |
| `/api/health`, `/api/schema` | GET | Mức sẵn sàng từng thành phần và hợp đồng của form. |
| `/api/predict`, `/api/ask` | POST | Phân loại hồ sơ nghiên cứu và truy xuất kiến thức. |
| `/api/history` | GET, DELETE | Xem hoặc xóa lịch sử lần chạy. |
| `/api/knowledge/graph` | GET | Đọc subgraph từ Neo4j. Trả `503` nếu dịch vụ chưa sẵn sàng. |
| `/api/knowledge/documents/{document_id}` | GET | Mở PDF qua ID trong manifest. |
| `/api/agent/status` | GET | Trạng thái cấu hình model và danh sách tool. |
| `/api/agent/chat`, `/api/agent/advice` | POST | Chat có tool hoặc giải thích một kết quả đã lưu. |
| `/api/agent/history`, `/api/agent/history/{run_id}` | GET | Xem danh sách và chi tiết hội thoại. |
| `/api/experiments`, `/api/artifact/{category}/{filename}` | GET | Đọc chỉ số và tệp kết quả được phép phục vụ. |

Endpoint artifact phục vụ CSV, JSON, PNG và TXT trong các nhóm cho phép. Các tệp mô hình như `mlp.pt` và `*.joblib` được backend nạp trực tiếp từ filesystem.

Nguồn trong dự án [API](../diabetes_demo/api.py), [giao diện và lời gọi API](../frontend/src/App.jsx).

## 10. Thí nghiệm Q-learning của AGENT02

Mã Python trong `legacy/agent02_experiment.py` là bản sao byte-for-byte của `agent02_code.tex`. Hai cửa hàng chọn giữ giá hoặc giảm giá trong mô phỏng. State tác tử quan sát gồm mức cầu thấp/cao và hành động trước của đối thủ. Bảng `Q[demand, competitor_previous_action, action]` có kích thước `2 × 2 × 2`. Reward là lợi nhuận mô phỏng tính từ số bán và lợi nhuận mỗi đơn vị. Rule-based giảm giá khi cầu cao và đối thủ vừa giảm giá, đồng thời giữ giá trong các trường hợp còn lại.

Trong train, RL dùng epsilon-greedy và giảm epsilon theo lịch. Q-learning tiến dần từ Q hiện tại về `reward + gamma × max Q` ở bước kế tiếp. Ở bước kết thúc episode, target chỉ còn reward. Khi đánh giá, agent chọn hành động greedy và giữ nguyên Q-table. Cấu hình baseline có 5.000 episode train, 20 lượt mỗi episode, 500 episode đánh giá và seed 42. Bài nhiều seed sử dụng `11, 22, 33, 44, 55`.

| Đánh giá reward trung bình mỗi lượt | Q-learning | Rule-based |
| --- | ---: | ---: |
| Baseline | 35,1275 | 34,9685 |
| Trung bình 5 seed | 34,8919 | 34,9321 |
| Độ lệch chuẩn mẫu qua 5 seed | 0,3132 | 0,2496 |

- Thử learning rate `0.01`, `0.1`, `0.5` lần lượt cho reward RL/lượt `35,2475`, `35,2475`, `28,5085`.
- Ba cấu hình exploration `low`, `baseline`, `high` đều cho `35,1045` reward RL/lượt trong lần thử đã lưu. Mỗi cấu hình alpha/epsilon trong bảng thực nghiệm mới dùng một training seed.
- Baseline và bài nhiều seed ghi tỷ lệ giảm giá `0%` khi đánh giá. Kết quả reward của hai tác tử gần nhau và chưa có kiểm định chứng minh ưu thế ổn định. State quan sát thiếu hành động trước của chính tác tử và số lượt còn lại, nên bài này cũng chưa chứng minh hội tụ tối ưu trong môi trường đầy đủ.

Toàn bộ Q-learning chạy trong demo thương mại độc lập. Luồng phân loại dùng học có giám sát và quy tắc điều phối tĩnh.

Nguồn trong dự án [mã AGENT02](../legacy/agent02_experiment.py), [script thực nghiệm](../diabetes_demo/rl_experiments.py), [manifest RL](../artifacts/rl/manifest.json), [kết quả nhiều seed](../artifacts/rl/multi_seed_summary.csv), [báo cáo kết quả](report/03_RESULTS.md).

## 11. Kiểm thử và cách đọc bằng chứng

| Hạng mục | Bằng chứng và phạm vi |
| --- | --- |
| **Kiểm thử Python chạy lại** | **46 test đạt** với `.venv` cục bộ, vô hiệu hóa Neo4j và OpenRouter cho lần chạy. Bộ test bao phủ API, split/preprocessing, routing, SQLite, nguồn PDF, nhánh semantic có mô phỏng, audit LLM có mô phỏng, xuất Cypher và Q-learning. |
| **Kiểm thử JavaScript chạy lại** | **2 test đạt** với `node --test tests/legacy_demo.test.cjs`, kiểm tra khởi tạo, biên episode, sinh giá trị Q khi train và reset demo cũ. |
| Model và RL | Đọc số từ CSV/JSON/checkpoint đã lưu. Lần tổng hợp này dùng lại artifact, không huấn luyện lại. |
| Benchmark retrieval lịch sử | Bộ nguồn cũ có 14 câu do tác giả soạn, gồm 11 câu trong phạm vi và 3 câu ngoài phạm vi. Hit@1 `10/11`, Hit@3 `11/11`, từ chối đúng `3/3`. |
| Kiểm thử lịch sử | `artifacts/test_results.xml` ghi 25 test ở lần trước. `http_smoke.json` và `workflow_evaluation.json` cũng phản ánh luồng cũ. |
| Tích hợp và trình duyệt | Lần tổng hợp này chưa chạy stack MySQL–Neo4j thật, gọi OpenRouter thật hoặc kiểm tra giao diện trên trình duyệt. |

**Hai điểm cần đối chiếu khi trích số liệu.** Benchmark 14 câu còn dùng ID tài liệu của bộ nguồn cũ. Muốn kết luận về năm PDF hoặc tìm kiếm ngữ nghĩa hiện tại cần cập nhật bộ câu hỏi và chạy đánh giá mới theo đúng backend. Ngoài ra, `evaluate_workflow()` vẫn so thứ tự cũ bắt đầu bằng `RuleBasedAgent`, trong khi luồng hiện tại bắt đầu bằng `ValidationAgent` rồi `SafetyAgent`. Vì vậy, nếu chạy lại script đánh giá, kiểm tra `agent_order` cần được cập nhật trước khi dùng làm tiêu chí nghiệm thu. Test API hiện hành kiểm tra thứ tự mới.

Nguồn trong dự án [kiểm thử API](../tests/test_api.py), [kiểm thử PDF và retrieval](../tests/test_knowledge.py), [kiểm thử audit](../tests/test_llm_audit.py), [script đánh giá](../diabetes_demo/evaluate.py), [benchmark lịch sử](../artifacts/retrieval/evaluation.json), [HTTP smoke lịch sử](../artifacts/http_smoke.json).

## 12. Chạy và demo dự án

### 12.1. Chạy cục bộ bằng các artifact có sẵn

Từ thư mục gốc, chạy lệnh dưới đây nếu `.venv` đã được cài và cấu hình hiện tại trỏ về đúng các dịch vụ bạn muốn dùng.

```powershell
.\.venv\Scripts\python.exe -m uvicorn diabetes_demo.api:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000`. Swagger UI ở `http://127.0.0.1:8000/docs`. Khi cần kiểm tra chế độ cục bộ SQLite và TF-IDF, đặt cấu hình ghi đè trong terminal trước lúc khởi động. Dùng một terminal riêng để các giá trị chỉ có hiệu lực trong phiên đó.

```powershell
$env:DATABASE_URL = 'sqlite:///runtime/demo.sqlite3'
$env:NEO4J_URI = ' '
$env:OPENROUTER_API_KEY = ' '
.\.venv\Scripts\python.exe -m uvicorn diabetes_demo.api:app --host 127.0.0.1 --port 8000
```

Ứng dụng ưu tiên biến môi trường trước file `.env` và cắt khoảng trắng, nên giá trị một dấu cách ở ví dụ trên cho phép vô hiệu hóa cấu hình tương ứng trong terminal đó. Nếu cần tạo môi trường mới, hướng dẫn local nằm trong README. Sau khi đổi nguồn React, dùng `npm.cmd run build` để tái tạo `web/`.

### 12.2. Chạy toàn bộ stack Docker

Dùng `.env.example` làm mẫu nếu chưa có `.env`. Đặt thông tin cấu hình của môi trường demo, sau đó chạy ở thư mục gốc.

```powershell
docker compose up --build -d
docker compose ps
curl.exe http://127.0.0.1:8000/api/health
```

Compose khởi động MySQL 8.4 và Neo4j 5.26, chờ healthcheck, rồi chạy backend. Entrypoint áp dụng Alembic, kiểm tra migration lịch sử SQLite, nhập dataset sạch, nhập graph PDF và vector index, sau đó mới mở Uvicorn. Lần đầu có thể cần tải dependencies, embedding và chờ nhập dữ liệu. Backend mở cổng `8000`, Neo4j Browser ở `7474`, Bolt ở `7687`. Kiểm tra riêng `database.ready`, `neo4j.ready` và `prediction_ready` trong JSON health.

Các lệnh huấn luyện và thực nghiệm riêng gồm `python -m diabetes_demo.train`, `python -m diabetes_demo.rl_experiments` và `python run_experiments.py --skip-rl` khi muốn giữ RL cũ. Lệnh chạy lại thực nghiệm có thể cập nhật artifact. Lưu ý phần benchmark và tiêu chí workflow lịch sử ở mục 11 trước khi dùng lệnh tổng để tái xuất kết quả.

### 12.3. Kịch bản trình bày

1. **Giới thiệu vấn đề.** Nêu câu hỏi nghiên cứu, tám đầu vào, nhãn đích và phạm vi hồ sơ giả định.
2. **Mở Tổng quan.** Chỉ nơi chạy API, trạng thái DB và chế độ kho tri thức của bản demo đang mở.
3. **Chạy hồ sơ mẫu.** Xem score, nhãn, safety và thông báo giải thích. Mở Workflow để đối chiếu các bước thật.
4. **Thử một nhánh khác.** Sửa tuổi thành `100` để minh họa sự khác nhau giữa schema đầu vào và miền huấn luyện, rồi đọc lý do PredictionAgent bị bỏ qua.
5. **Hỏi kho tri thức.** Dùng câu mẫu “HbA1c phản ánh điều gì?” và mở trang PDF từ evidence. Nếu đã cấu hình LLM, hỏi lại qua chat và mở tool call để xem mô hình dùng công cụ nào.
6. **Giải thích kết quả.** Đọc Recall cùng Accuracy và chỉ 574 mẫu nhãn `1` mà MLP bỏ sót. Chuyển sang thí nghiệm RL để mô tả state, action, reward và cách tách train/evaluation.

Nguồn trong dự án [hướng dẫn chạy](../README.md), [cấu hình mẫu](../.env.example), [entrypoint Docker](../scripts/docker-entrypoint.sh), [kịch bản demo](report/04_DEMO_SCRIPT.md), [câu hỏi bảo vệ](DEFENSE_QA.md).

## 13. Đọc mã theo mục đích

| Muốn hiểu điều gì? | Bắt đầu ở đâu? |
| --- | --- |
| Form gửi gì và API nhận gì | [Schema](../diabetes_demo/schema.py) → [FastAPI](../diabetes_demo/api.py) → [React](../frontend/src/App.jsx) |
| Dataset thành model như thế nào | [Data](../diabetes_demo/data.py) → [Train](../diabetes_demo/train.py) → [MLP](../diabetes_demo/model.py) → [metrics](../artifacts/ml/evaluation.json) |
| Vì sao một node được chạy hoặc bỏ qua | [LangGraph](../diabetes_demo/langgraph_workflow.py) → [AgentState](../diabetes_demo/agent_state.py) → [Orchestrator](../diabetes_demo/orchestrator.py) |
| PDF nào tạo ra câu trả lời | [Manifest](../knowledge_base/manifest.json) → [KnowledgeAgent](../diabetes_demo/knowledge.py) → [Neo4j](../diabetes_demo/graph_knowledge.py) |
| LLM chọn tool rồi làm gì | [Tool registry](../diabetes_demo/langchain_tools.py) → [LLM agent](../diabetes_demo/llm_agent.py) → [audit test](../tests/test_llm_audit.py) |
| Lịch sử nằm trong bảng nào | [SQLAlchemy schema](../diabetes_demo/database.py) → [DemoStore](../diabetes_demo/storage.py) |
| Bài AGENT02 kế thừa phần nào | [Mã Python gốc](../legacy/agent02_experiment.py) → [script chạy RL](../diabetes_demo/rl_experiments.py) → [kết quả nhiều seed](../artifacts/rl/multi_seed_summary.csv) |

Dự án đã có một luồng demo hoàn chỉnh ở cấp phần mềm, từ form hoặc câu hỏi đến kết quả và dấu vết xử lý có thể tra lại. Giá trị thực nghiệm nằm ở pipeline có thể đối chiếu bằng artifact, cách chia dữ liệu có kiểm soát trùng hồ sơ theo đặc trưng, việc trình bày Recall cùng Accuracy và khả năng truy ngược bằng chứng đến trang PDF. Các kết luận về khả năng tổng quát của mô hình, chất lượng benchmark PDF/GraphRAG và độ ổn định của tích hợp trực tiếp cần các lần đánh giá tương ứng.
