from sentence_transformers import CrossEncoder
import sys

# Cấu hình UTF-8 cho console để in tiếng Việt không bị lỗi trên Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass

class LegalReranker:
    """
    Bộ tái xếp hạng (Reranker) sử dụng mô hình Cross-Encoder để tối ưu hóa vị trí các tài liệu
    đưa vào context của LLM.
    """
    def __init__(self, model_name="namdp-ptit/ViRanker"):
        print(f"Đang tải mô hình Reranker Cross-Encoder: {model_name}...")
        self.model = CrossEncoder(model_name)
        
    def rerank(self, query, candidates, top_k=5):
        """
        Tái xếp hạng danh sách candidates (được lấy từ Stage 1) dựa trên Query.
        Candidates là một list các object chứa thông tin điều luật.
        """
        if not candidates:
            return []
            
        # Chuẩn bị danh sách các cặp (query, document) để đưa vào mô hình Cross-Encoder
        pairs = []
        for cand in candidates:
            # cand có thể là tuple (art_dict, score) hoặc chỉ là art_dict
            art = cand[0] if isinstance(cand, tuple) else cand
            pairs.append([query, art["search_content"]])
            
        # Dự đoán điểm số mức độ tương quan chéo
        scores = self.model.predict(pairs)
        
        # Gán điểm và sắp xếp lại
        ranked_candidates = []
        for i, cand in enumerate(candidates):
            art = cand[0] if isinstance(cand, tuple) else cand
            ranked_candidates.append((art, float(scores[i])))
            
        # Sắp xếp giảm dần theo điểm số
        ranked_candidates = sorted(ranked_candidates, key=lambda x: x[1], reverse=True)
        
        return ranked_candidates[:top_k]
