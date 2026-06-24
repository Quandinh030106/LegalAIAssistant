import os
import json
import re
import argparse
import torch
import sys
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Cập nhật sys.path để import được config và các module khác
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as config
from src.data_utils import load_alqac_corpus
from src.retrieval import LegalRetriever
# Sửa import lỗi nếu có ký tự lạ
from src.reranker import LegalReranker

# Cấu hình UTF-8 cho console để in tiếng Việt không bị lỗi trên Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass

def load_llm_for_inference(use_lora=False):
    """
    Tải LLM phục vụ suy luận. Hỗ trợ tự động chuyển sang mô hình nền (Baseline)
    nếu chưa huấn luyện xong LoRA.
    """
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_LLM_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Sử dụng cấu hình nén 4-bit để tránh tràn VRAM local (RTX 3050 6GB)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    print(f"Đang tải LLM ở định dạng 4-bit: {config.BASE_LLM_MODEL}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.BASE_LLM_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    if use_lora and os.path.exists(config.OUTPUT_MODEL_DIR):
        print(f"Đang tải trọng số LoRA đã fine-tune từ: {config.OUTPUT_MODEL_DIR}...")
        model = PeftModel.from_pretrained(base_model, config.OUTPUT_MODEL_DIR)
        return model, tokenizer
    else:
        print("Lưu ý: Không tìm thấy trọng số LoRA hoặc use_lora=False. Đang sử dụng mô hình nền (Baseline RAG).")
        return base_model, tokenizer

def format_inference_prompt(question, context):
    """
    Định dạng cấu trúc prompt giống hệt lúc train cho Vistral-7B-Chat.
    """
    system_prompt = (
        "Bạn là một trợ lý pháp lý AI chuyên nghiệp cho doanh nghiệp Việt Nam. "
        "Hãy trả lời câu hỏi dựa trên các điều luật được cung cấp dưới đây. "
        "Tránh bịa đặt thông tin và trích dẫn điều luật chính xác."
    )
    
    user_prompt = f"Cơ sở pháp lý:\n{context}\n\nCâu hỏi:\n{question}"
    
    return f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"

def generate_answer(model, tokenizer, prompt):
    """
    Sinh câu trả lời từ mô hình.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1, # Thiết lập nhiệt độ thấp để câu trả lời có tính khách quan, chính xác
            do_sample=False,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id
        )
    # Cắt bỏ phần prompt đầu vào, chỉ lấy câu trả lời mới sinh ra
    generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return generated_text.strip()

def extract_metadata_from_reranked(top_articles):
    """
    Dựa trên kết quả top các điều luật sau khi rerank, tự động trích xuất
    relevant_docs và relevant_articles theo cấu trúc quy định của cuộc thi.
    """
    relevant_docs = set()
    relevant_articles = []
    
    for art, score in top_articles:
        law_id = art["law_id"]
        law_name = art["law_name"]
        art_id = art["article_id"]
        
        # Định dạng relevant_docs: <document_code>|<document_name>
        doc_str = f"{law_id}|{law_name}"
        relevant_docs.add(doc_str)
        
        # Định dạng relevant_articles: <document_code>|<document_name>|<article_id>
        art_str = f"{law_id}|{law_name}|{art_id}"
        if art_str not in relevant_articles:
            relevant_articles.append(art_str)
            
    return list(relevant_docs), relevant_articles

def run_inference_pipeline(args):
    # 1. Đọc dữ liệu tập câu hỏi cần test
    test_input_path = config.TEST_INPUT_FILE
    alt_paths = [
        test_input_path,
        os.path.join(config.BASE_DIR, "R2AIStage1DTest.json"),
        os.path.join(config.DATA_DIR, "R2AIStage1DTest.json"),
        os.path.join(config.BASE_DIR, "R2AIStage1Test.json"),
        os.path.join(config.DATA_DIR, "R2AIStage1Test.json"),
        os.path.join(config.BASE_DIR, "R2AIStage1DATA.json"),
        os.path.join(config.DATA_DIR, "R2AIStage1DATA.json")
    ]
    
    # Tự động tìm kiếm trong các thư mục Dataset được mount ở /kaggle/input
    kaggle_input_dir = "/kaggle/input"
    if os.path.exists(kaggle_input_dir):
        for root, dirs, files in os.walk(kaggle_input_dir):
            for file in files:
                if file in ["R2AIStage1DTest.json", "R2AIStage1Test.json", "R2AIStage1DATA.json"]:
                    alt_paths.append(os.path.join(root, file))
    
    for path in alt_paths:
        if os.path.exists(path):
            test_input_path = path
            break
            
    if not os.path.exists(test_input_path):
        print(f"Lỗi: Không tìm thấy file test đầu vào tại bất kỳ đường dẫn nào: {alt_paths}")
        return
        
    print(f"Đang đọc dữ liệu câu hỏi từ: {test_input_path}")
    with open(test_input_path, "r", encoding="utf-8") as f:
        test_questions = json.load(f)
        
    if args.test_limit:
        test_questions = test_questions[:args.test_limit]
        print(f"Chỉ chạy thử nghiệm trên {args.test_limit} câu hỏi đầu tiên.")

    # 2. Đọc cơ sở dữ liệu luật (Corpus) từ ALQAC để làm công cụ tra cứu
    # Mặc định sử dụng thư mục dữ liệu năm 2024 để tìm kiếm
    alqac_year_dir = os.path.join(config.ALQAC_DIR, args.data_year)
    print(f"Đang đọc kho dữ liệu luật (Corpus) từ: {alqac_year_dir}...")
    corpus = load_alqac_corpus(alqac_year_dir)
    
    # 3. Khởi tạo Retriever & Reranker
    print("Khởi tạo hệ thống tìm kiếm Hybrid Retriever...")
    retriever = LegalRetriever(corpus, config.EMBEDDING_MODEL_NAME)
    print("Khởi tạo hệ thống tái xếp hạng Reranker...")
    reranker = LegalReranker(config.RERANKER_MODEL_NAME)
    
    # 4. Tải LLM
    model, tokenizer = load_llm_for_inference(use_lora=args.use_lora)
    
    results = []
    
    print("\nBắt đầu xử lý danh sách câu hỏi...")
    for idx, q in enumerate(test_questions):
        q_id = q.get("id")
        question = q.get("question", "")
        print(f"[{idx+1}/{len(test_questions)}] Đang xử lý câu hỏi ID {q_id}: '{question[:50]}...'")
        
        # Bước A: Tìm kiếm thô (Stage 1)
        candidates = retriever.retrieve(question, top_k=20)
        
        # Bước B: Tái xếp hạng (Stage 2)
        top_articles = reranker.rerank(question, candidates, top_k=3)
        
        # Bước C: Tạo Context từ Top các điều luật tìm được
        contexts = []
        for art, score in top_articles:
            contexts.append(f"[{art['law_name']} - {art['article_id']}]: {art['text']}")
        context_str = "\n\n".join(contexts)
        
        # Bước D: Gọi LLM sinh câu trả lời (Stage 3)
        prompt = format_inference_prompt(question, context_str)
        answer = generate_answer(model, tokenizer, prompt)
        
        # Bước E: Trích xuất metadata cho định dạng kết quả nộp bài
        relevant_docs, relevant_articles = extract_metadata_from_reranked(top_articles)
        
        results.append({
            "id": q_id,
            "question": question,
            "answer": answer,
            "relevant_docs": relevant_docs,
            "relevant_articles": relevant_articles
        })

    # 5. Lưu kết quả chuẩn định dạng results.json
    os.makedirs(os.path.dirname(config.OUTPUT_RESULT_FILE), exist_ok=True)
    with open(config.OUTPUT_RESULT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        
    print(f"\nĐã xuất kết quả thành công ra file: {config.OUTPUT_RESULT_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy suy luận sinh kết quả results.json")
    parser.add_argument("--use_lora", action="store_true", help="Sử dụng trọng số LoRA đã huấn luyện (nếu có)")
    parser.add_argument("--test_limit", type=int, default=None, help="Giới hạn số lượng câu hỏi test thử nghiệm")
    parser.add_argument("--data_year", type=str, default="ALQAC_2024", help="Chọn năm dữ liệu corpus để tra cứu")
    
    args = parser.parse_args()
    run_inference_pipeline(args)
