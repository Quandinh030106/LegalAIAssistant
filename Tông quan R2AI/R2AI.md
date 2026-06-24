# Competition Brief: Road to AI 2026

## 1. Context & Task Overview
* **Domain:** Vietnamese Legal NLP (specifically focused on SMEs: Corporate Law, Tax, Labor, Contracts).
* **Core Challenge:** Build a Vietnamese Legal Information Retrieval (IR) & Question Answering (QA) system.
* **System Objectives:**
    1.  **Accurate Legal Retrieval:** Query official legal databases; match query meanings to ground truth laws.
    2.  **Vietnamese Question Answering:** Generate natural language answers based *strictly* on retrieved laws.
    3.  **Strict Grounding & Citation:** Output explicit sources to prevent hallucinations.
    4.  **Preliminary Advisory & Disclaimer:** Provide basic guidance, compliance risk alerts, and an AI disclaimer.
    5.  **Factuality Control:** Zero tolerance for fabricated laws or citations.

---

## 2. Key Timeline (UTC+07:00 / Vietnam Time)
* **June 03, 2026 (00:00):** Opening Ceremony & Test Set Release.
* **June 30, 2026 (23:59):** Submission System Closure (Hard Deadline).
* **July 05, 2026 (23:59):** Top 10 Announcement (Advance to DemoDay).
* **July 11, 2026:** DemoDay & Final Results Announcement.

---

## 3. Constraints & Model Rules
* **Pre-trained Language Models (PLMs) / LLMs:**
    * **Architecture:** Must be Open-Source (public weights, free for research).
    * **Size Restriction:** Strictly **less than 14B parameters (< 14B)**.
    * **Cut-off Date:** Released publicly before **March 01, 2026**.
    * **Banned Models:** Closed-source commercial APIs (e.g., GPT-4o, Gemini, DeepSeek API, etc.) are **strictly forbidden**.
* **Data Restrictions:**
    * **No Training/Dev Data Provided:** Only the `test set` is provided.
    * **External Data:** Allowed (crawling, open datasets, chunking/embedding optimization), but **must be cited with clear origin tracking** in the final report.
* **Reproducibility Requirement:** Model download links and reproduction steps must be detailed in the working notes paper.

---

## 4. Evaluation Metrics
Final scores are computed using **Macro-Averaging** (calculated per query, then averaged).

### 4.1 Information Retrieval (IR) Task
Evaluates the capability to extract exact matching laws based on pattern recognition (`Điều X`) within the submission's text fields.
* **Precision:** $\text{Average of } \frac{\text{Correctly Retrieved Articles}}{\text{Total Total Retrieved Articles}}$ per query.
* **Recall:** $\text{Average of } \frac{\text{Correctly Retrieved Articles}}{\text{Total Ground Truth Articles}}$ per query.
* **Primary IR Metric ($F_2$ Score):** Focuses heavily on recall.
    $$F_2 = \frac{5 \times \text{Precision} \times \text{Recall}}{4 \times \text{Precision} + \text{Recall}}$$

### 4.2 Legal Question Answering (QA) Task
Evaluated via 5 dimensions scored weekly by **LLM-as-a-Judge** and validated by **Human Legal Experts**:
1.  **Legal Basis Accuracy (Automated):** Check if at least one legal reference is correctly extracted from the text answer.
2.  **Content Accuracy:** Alignment of the response text with real statutory interpretations.
3.  **Completeness & Comprehensiveness:** Extent of coverage of the target question.
4.  **Practical Application:** Feasibility of the legal guidance in corporate scenarios.
5.  **Clarity & Readability:** Accessibility for non-expert business operators.

---

## 5. Data & Submission Schema

### 5.1 Input Schema (Test Set)
The test dataset contains JSON objects formatted as follows:
```json
{
  "id": 1,
  "question": "Doanh nghiệp nhỏ và vừa phải đáp ứng điều kiện nào để được hỗ trợ theo Luật Hỗ trợ doanh nghiệp nhỏ và vừa?"
}
```
### 5.2 Output Schema(results.json)
Every submission must yield a single, flat JSON file named exactly results.json.
```json
[
  {
    "id": 1,
    "question": "Doanh nghiệp nhỏ và vừa phải đáp ứng điều kiện nào để được hỗ trợ theo Luật Hỗ trợ doanh nghiệp nhỏ và vừa?",
    "answer": "Doanh nghiệp được hỗ trợ khi được thành lập, tổ chức và hoạt động theo pháp luật về doanh nghiệp; đáp ứng tiêu chí doanh nghiệp nhỏ và vừa, gồm số lao động tham gia bảo hiểm xã hội bình quân năm không quá 200 người và đáp ứng một trong hai tiêu chí: tổng nguồn vốn không quá 100 tỷ đồng hoặc tổng doanh thu của năm trước liền kề không quá 300 tỷ đồng. Ngoài ra, doanh nghiệp phải đáp ứng điều kiện cụ thể của từng nội dung hỗ trợ và thực hiện đầy đủ nghĩa vụ, trách nhiệm theo Luật Hỗ trợ doanh nghiệp nhỏ và vừa và pháp luật có liên quan.",
    "relevant_docs": [
      "04/2017/QH14|Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa",
      "80/2021/NĐ-CP|Nghị định 80/2021/NĐ-CP Quy định chi tiết và hướng dẫn thi hành một số điều của Luật Hỗ trợ doanh nghiệp nhỏ và vừa"
    ],
    "relevant_articles": [
      "04/2017/QH14|Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa|Điều 4",
      "04/2017/QH14|Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa|Điều 5",
      "80/2021/NĐ-CP|Nghị định 80/2021/NĐ-CP Quy định chi tiết và hướng dẫn thi hành một số điều của Luật Hỗ trợ doanh nghiệp nhỏ và vừa|Điều 5"
    ]
  }
]
```
Key Formatting Rules for Generation Pipelines:
relevant_docs Syntax: <document_code>|<document_name>

relevant_articles Syntax: <document_code>|<document_name>|<article_id>

Strict Rule: <document_name> must construct exactly as: Document Type + Document Code + Summary Title (e.g., Luật 04/2017/QH14 Luật Hỗ trợ doanh nghiệp nhỏ và vừa).

Auto-Extraction Pipeline: Ensure the answer text contains standard patterns like "Điều X" (e.g., "Điều 4") because the evaluation engine auto-extracts text strings inside answer to cross-validate against relevant_articles.

## 6. Submission Mechanics & Protocol

Packaging Requirement: The file results.json must be compressed into a flat .zip archive. No subfolders allowed inside the root level of the zip.

Linux/macOS command: zip submission.zip results.json

Windows PowerShell command: Compress-Archive -Path results.json -DestinationPath submission.zip

Target URL: Upload via My Submissions dashboard at http://leaderboard.aiguru.com.vn/.

Submission Limits:

Daily Max: 10 submissions per day.

Private Phase Total Cap: Max 5 total valid submissions per user during the Private Phase.

QA Promotion Routine: The QA evaluation does not run on every submission automatically. The team must manually Promote a specific run to the leaderboard. QA evaluations run on a weekly cycle based on whichever submission is active on the leaderboard at the time of the review.

Finality Condition: Rank is provisional until the working notes paper (methodology documentation) is submitted and audited by the organizers.