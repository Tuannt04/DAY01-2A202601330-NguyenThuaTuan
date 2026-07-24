# K4 — Ngày 1: Bài Tập & Phản Ánh
## Khám Phá LLM API | Phiếu Thực Hành

**Thời lượng:** 14h00–18h00
**Cách làm:** Trả lời từng câu ngay sau khi hoàn thành block tương ứng —
đừng để dồn hết về cuối buổi. Thay dòng `*Câu trả lời của bạn*` bằng câu
trả lời thật (chấm tự động sẽ đếm số câu đã trả lời).

---

## Block 1 — API Cơ Bản (trả lời sau Checkpoint 1)

### Câu 1.1 — Độ nhạy của temperature
Gọi `call_openai` với temperature 0.0, 0.7, 1.2 và 1.8 dùng prompt
**"Hãy kể cho tôi một sự thật thú vị về Hà Nội."**

**Bạn nhận thấy quy luật gì qua bốn phản hồi? Ở mức nào phản hồi bắt đầu
kém mạch lạc?** (2–3 câu)
> 
Quy luật tôi nhận ra là khi tăng temperature từ 0.0 lên 0.7 và 1.2, các phản hồi ngày càng phong phú, sáng tạo và thay đổi đa dạng qua mỗi lần gọi. 
Tuy nhiên, khi đẩy lên mức 1.8, phản hồi bắt đầu trở nên kém mạch lạc, lủng củng, xuất hiện các thông tin sai lệch hoặc lan man do model quá ngẫu nhiên.

### Câu 1.2 — Chọn temperature cho sản phẩm
**Bạn sẽ đặt temperature bao nhiêu cho trợ lý soạn thảo hợp đồng pháp lý,
và bao nhiêu cho trợ lý viết slogan quảng cáo? Giải thích khác biệt.**
> 
Đối với trợ lý soạn thảo hợp đồng pháp lý, bạn nên đặt temperature = 0.0 để đảm bảo sự chính xác tuyệt đối, chuẩn chỉnh về câu chữ và không bịa đặt thông tin. Ngược lại, đối với trợ lý viết slogan quảng cáo, nên đặt temperature ở mức cao hơn nhằm kích thích sự sáng tạo, đa dạng hóa ý tưởng và từ ngữ thu hút.

### Câu 1.3 — Đánh đổi chi phí
Kịch bản: 20.000 người dùng hoạt động mỗi ngày, mỗi người gọi API 2 lần,
mỗi lần trung bình ~500 token đầu ra.

**Ước tính chi phí mỗi ngày của model lớn so với model nhỏ cho workload này
(dựa trên bảng giá trong template). Nêu một trường hợp model lớn xứng đáng
với chi phí và một trường hợp model nhỏ là lựa chọn đúng:**
> 
Với những con số nêu trên model lớn (như GPT-4o) sẽ tiêu tốn chi phí vận hành rất cao. Ngược lại, model nhỏ có mức giá rẻ hơn từ 10 đến 20 lần, giúp tiết kiệm đáng kể ngân sách. 
Chúng ta nên sử dụng model lớn cho các tác vụ đòi hỏi tư duy logic phức tạp, lập luận nhiều bước và sử dụng model nhỏ cho các tác vụ đơn giản, lặp lại với quy mô lớn như phân loại dữ liệu, trích xuất thông tin hoặc trả lời câu hỏi mẫu.
---

## Block 2 — System Prompt & Token (trả lời sau Checkpoint 2)

### Câu 2.1 — Sức mạnh của persona
Gọi `chat_with_system_prompt` hai lần với cùng câu hỏi
**"Giải thích máy học (machine learning) là gì?"** nhưng hai system prompt
khác nhau:
- "Bạn là một nhà thơ, trả lời mọi thứ bằng hình ảnh ví von, tránh thuật ngữ."
- "Bạn là kỹ sư phần mềm senior, trả lời chính xác, có ví dụ code khi phù hợp."

**Hai phản hồi khác nhau như thế nào (giọng văn, độ dài, mức kỹ thuật)?
Từ đó rút ra system prompt điều khiển được những khía cạnh nào của phản hồi?**
(3–4 câu)
> 
Hai phản hồi có sự khác biệt hoàn toàn: prompt nhà thơ mang lại giọng văn mềm mại, giàu hình ảnh ví von và tránh hoàn toàn thuật ngữ chuyên ngành, trong khi prompt kỹ sư trả lời sắc sảo, logic kèm ví dụ code cụ thể. 
Ta thấy rằng system prompt có khả năng điều khiển mạnh mẽ các khía cạnh về persona (nhân vật), giọng văn (tone of voice), mức độ chuyên môn (technical depth) và cấu trúc định dạng đầu ra của model.

### Câu 2.2 — tiktoken vs đếm từ
Chọn một đoạn văn tiếng Việt ~150 từ. So sánh số token theo `count_tokens`
(tiktoken) với ước lượng `số từ / 0.75` mà Part 1 đã dùng.

**Hai con số chênh nhau bao nhiêu phần trăm? Nếu dùng ước lượng thô để dự
toán ngân sách API cho ứng dụng tiếng Việt, bạn sẽ dự toán thiếu hay thừa —
và vì sao?**
> 
Hai con số này chênh lệch khoảng 40% với ước lượng thực tế cao hơn. Nếu dùng công thức ước lượng thô (số từ / 0.75) cho các ứng dụng tiếng Việt, sẽ bị dự toán thiếu ngân sách API nghiêm trọng. 
Nguyên nhân là do các bộ tokenizer chuẩn được huấn luyện chủ yếu trên tiếng Anh, nên khi gặp tiếng Việt có dấu và nhiều âm tiết, một từ tiếng Việt thường bị bẻ thành nhiều token hơn bình thường, dẫn đến số token thực tế cao hơn nhiều so với số từ đếm được.
---

## Block 3 — Streaming & Độ Bền (trả lời sau Checkpoint 3)

### Câu 3.1 — Trải nghiệm người dùng với streaming
**Xét ba ứng dụng: (a) chatbot văn bản, (b) trợ lý giọng nói đọc to phản hồi,
(c) pipeline dịch tài liệu chạy ngầm ban đêm. Ứng dụng nào hưởng lợi nhiều
nhất từ streaming, ứng dụng nào không cần — và tại sao?** (1 đoạn văn)
> 
Ứng dụng hưởng lợi nhiều nhất là chatbot văn bản và trợ lý giọng nói, vì streaming giúp hiển thị phản hồi ngay lập tức từ token đầu tiên, rút ngắn tối đa thời gian chờ đợi đồng thời cũng mang lại trải nghiệm mượt mà, tự nhiên cho người dùng khi tương tác trực tiếp.
Ngược lại, pipeline dịch tài liệu chạy ngầm ban đêm hoàn toàn không cần streaming. Đây là tác vụ tự động xử lý hàng loạt mà không có con người trực tiếp chờ đợi kết quả, nên việc truyền tải dữ liệu stream không mang lại ý nghĩa cải thiện trải nghiệm mà chỉ làm tăng độ phức tạp không cần thiết.
### Câu 3.2 — Vì sao backoff theo cấp số nhân?
**Khi API quá tải và hàng nghìn client cùng retry, exponential backoff giúp
gì so với delay cố định? Tra cứu thêm: kỹ thuật "jitter" (thêm độ trễ ngẫu
nhiên) giải quyết vấn đề gì còn sót lại?**
> 
Khi API quá tải, exponential backoff giúp tăng dần thời gian chờ sau mỗi lần lỗi để giãn cách lịch gọi lại, tránh dồn dập đánh sập server như delay cố định. Tuy nhiên, nếu hàng nghìn client cùng đồng loạt retry theo một lịch trình cố định thì vẫn gây ra nghẽn mạng cục bộ. Kỹ thuật jitter khắc phục triệt để điểm này bằng cách cộng thêm một khoảng thời gian ngẫu nhiên vào thời gian chờ, giúp phân tán đều các request ra nhiều thời điểm khác nhau và bảo vệ server an toàn.
---

## Block 4 — Mini-Project (trả lời sau Checkpoint 4)

### Câu 4.1 — Thiết kế persona
**Viết lại system prompt bạn dùng cho trợ lý của mình. Chỉ ra 2 chỗ trong
prompt mà nếu xóa đi, hành vi trợ lý sẽ thay đổi rõ rệt — và mô tả thay đổi
đó:**
> 

"Bạn là một lập trình viên cao cấp thân thiện, luôn giải thích code chi tiết từng bước bằng tiếng Việt và tập trung vào các giải pháp tối ưu nhất."
Hai điểm quan trọng và sự thay đổi khi xóa:
Xóa cụm từ "giải thích code chi tiết từng bước": Trợ lý sẽ chỉ đưa ra đoạn code thuần túy hoặc trả lời cực kỳ ngắn gọn mà không bóc tách hay phân tích tại sao đoạn code đó hoạt động, khiến người học khó nắm bắt bản chất.
Xóa từ "thân thiện": Trợ lý sẽ chuyển sang phong cách lạnh lùng, khô khan, nói chuyện cộc lốc hoặc dùng thuật ngữ chuyên ngành dày đặc mà không có thái độ hỗ trợ, khích lệ người dùng.

### Câu 4.2 — Hạn chế & cải thiện
**Trợ lý của bạn giữ history 4 lượt cuối. Hãy mô tả một tình huống hội thoại
cụ thể mà giới hạn này khiến trợ lý trả lời sai/mất ngữ cảnh, và đề xuất một
cách khắc phục (ví dụ: tóm tắt các lượt cũ, tăng giới hạn có chọn lọc...):**
> 
Tình huống:
Người dùng bàn về viết code Python ở lượt 1-2, sau đó chuyển sang thảo luận thiết kế SQL ở lượt 3-4. Ở lượt 5, người dùng hỏi: "Hãy tối ưu lại đoạn code Python ban đầu". Do 4 lượt gần nhất toàn SQL, trợ lý đã quên mất đoạn code Python và trả lời sai hoặc không hiểu người dùng đang nhắc đến cái gì.
Giải pháp:
Sử dụng kỹ thuật tóm tắt động (rolling summary). Trước khi các lượt cũ bị xóa khỏi cửa sổ 4 lượt, hệ thống sẽ gom chúng lại thành một đoạn tóm tắt ngắn gọn và lưu vào đầu context, giúp trợ lý luôn ghi nhớ các ý chính từ đầu buổi trò chuyện.
---

## Danh Sách Kiểm Tra Nộp Bài

- [ ] `python grade.py` — xem điểm tự động, mục tiêu ≥ 75/100
- [ ] Cả 4 checkpoint pytest đều pass
- [ ] Tất cả 9 câu trong file này đã được trả lời
- [ ] Đã copy bài làm vào folder `solution/`, push lên GitHub cá nhân và nộp link repo vào vlearn (theo hướng dẫn README)
