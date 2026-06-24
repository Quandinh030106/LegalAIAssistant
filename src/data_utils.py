import os
import json
import re
import sys
from torch.utils.data import Dataset

# Cấu hình UTF-8 cho console để in tiếng Việt không bị lỗi trên Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass

def load_alqac_corpus(alqac_year_dir):
    """
    Load toàn bộ các văn bản luật trong thư mục corpus của ALQAC hoặc từ file law.json trực tiếp.
    """
    corpus = {}
    
    # 1. Thử load từ file law.json trực tiếp nếu tồn tại (như trong ALQAC_2024)
    law_json_path = os.path.join(alqac_year_dir, "law.json")
    if os.path.exists(law_json_path):
        try:
            with open(law_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    law_id = item.get("id") or item.get("law_id")
                    if law_id:
                        corpus[law_id] = item
            print(f"Đã tải thành công corpus từ file law.json ({len(corpus)} văn bản).")
            return corpus
        except Exception as e:
            print(f"Lỗi khi đọc file law.json: {e}")
            
    # 2. Thử load từ thư mục corpus cũ
    corpus_dir = os.path.join(alqac_year_dir, "corpus")
    if not os.path.exists(corpus_dir):
        print(f"Cảnh báo: Không tìm thấy thư mục corpus hoặc file law.json tại: {alqac_year_dir}")
        return corpus
        
    for file_name in os.listdir(corpus_dir):
        if file_name.endswith(".json"):
            file_path = os.path.join(corpus_dir, file_name)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # Một số file corpus có thể có cấu trúc là list hoặc dict
                    if isinstance(data, list):
                        for item in data:
                            law_id = item.get("law_id") or item.get("id")
                            if law_id:
                                corpus[law_id] = item
                    elif isinstance(data, dict):
                        law_id = data.get("law_id") or data.get("id")
                        if law_id:
                            corpus[law_id] = data
            except Exception as e:
                print(f"Lỗi khi đọc file corpus {file_name}: {e}")
    return corpus

def load_alqac_qa_pairs(file_path):
    """
    Đọc danh sách các câu hỏi và các điều luật liên quan (Gold labels) từ train.json hoặc test_gold.json.
    """
    if not os.path.exists(file_path):
        print(f"Cảnh báo: Không tìm thấy file QA tại: {file_path}")
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Lỗi khi đọc file QA {file_path}: {e}")
        return []

def get_article_content(corpus, law_id, article_id):
    """
    Truy xuất nội dung cụ thể của một Điều luật từ corpus.
    """
    law = corpus.get(law_id)
    if not law:
        return ""
    
    # Tìm kiếm điều luật trong trường articles của văn bản pháp luật
    articles = law.get("articles", [])
    for article in articles:
        # Chuẩn hóa so sánh tên điều (ví dụ: "Điều 4" vs "4" hoặc "Điều 4.")
        art_name = article.get("id", "").strip().lower()
        target_art = article_id.strip().lower()
        if target_art in art_name or art_name in target_art:
            return article.get("text", "")
            
    return ""

def format_sft_prompt(question, context, answer):
    """
    Định dạng dữ liệu theo đúng Chat Template của Vistral-7B-Chat.
    """
    system_prompt = (
        "Bạn là một trợ lý pháp lý AI chuyên nghiệp cho doanh nghiệp Việt Nam. "
        "Hãy trả lời câu hỏi dựa trên các điều luật được cung cấp dưới đây. "
        "Tránh bịa đặt thông tin và trích dẫn điều luật chính xác."
    )
    
    user_prompt = f"Cơ sở pháp lý:\n{context}\n\nCâu hỏi:\n{question}"
    
    # Template Mistral / Vistral Chat
    prompt = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST] {answer} </s>"
    return prompt

class LegalSFTDataset(Dataset):
    """
    PyTorch Dataset để huấn luyện mô hình SFT Vistral-7B-Chat.
    """
    def __init__(self, qa_pairs, corpus, tokenizer, max_length=1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        self.column_names = ["input_ids", "attention_mask", "labels"]
        
        # Hỗ trợ truyền danh sách các cặp (qa_pairs, corpus) để gộp nhiều năm dữ liệu
        if isinstance(qa_pairs, list) and len(qa_pairs) > 0 and isinstance(qa_pairs[0], tuple):
            dataset_runs = qa_pairs
        else:
            dataset_runs = [(qa_pairs, corpus)]
            
        for qa_list, corp_dict in dataset_runs:
            for qa in qa_list:
                question = qa.get("question", "") or qa.get("text", "")
                # Lấy câu trả lời mẫu (Nếu không có, sử dụng văn bản điều luật hoặc tóm tắt làm câu trả lời)
                answer = qa.get("answer", "")
                
                # Xây dựng context từ các điều luật liên quan
                relevant_articles = qa.get("relevant_articles", [])
                contexts = []
                for art in relevant_articles:
                    law_id = art.get("law_id")
                    article_id = art.get("article_id")
                    content = get_article_content(corp_dict, law_id, article_id)
                    if content:
                        contexts.append(f"[{law_id} - {article_id}]: {content}")
                
                context_str = "\n\n".join(contexts)
                
                if not answer and contexts:
                    # Nếu không có câu trả lời mẫu trong tập dữ liệu, ta dùng chính nội dung điều luật làm câu trả lời tham khảo
                    answer = f"Theo quy định của pháp luật:\n" + "\n".join([c.split("]: ")[1] for c in contexts])
                    
                if question and context_str and answer:
                    prompt_text = format_sft_prompt(question, context_str, answer)
                    self.examples.append(prompt_text)
                
    def __len__(self):
        return len(self.examples)
        
    def __getitem__(self, idx):
        text = self.examples[idx]
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None
        )
        # Thêm nhãn để tính loss (nhãn chính là input_ids)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
