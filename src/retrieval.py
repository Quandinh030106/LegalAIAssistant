import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
import sys

# Cấu hình UTF-8 cho console để in tiếng Việt không bị lỗi trên Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass

class LegalRetriever:
    """
    Hệ thống truy xuất lai (Hybrid Retrieval) kết hợp BM25 (Sparse) và Vector Search (Dense)
    để tối ưu hóa Recall (chỉ số F2).
    """
    def __init__(self, corpus_dict, embedding_model_name="AITeamVN/Vietnamese_Embedding_v2"):
        self.corpus_dict = corpus_dict
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        # Biến đổi corpus thành danh sách phẳng các Điều luật (Articles)
        self.articles = []
        for law_id, law in corpus_dict.items():
            law_name = law.get("law_name") or law.get("title") or law_id
            for article in law.get("articles", []):
                art_id = article.get("id") or article.get("title")
                text = article.get("text", "")
                
                # Tạo tiêu đề ngữ cảnh đầy đủ cho Điều luật
                full_metadata_text = f"{law_name} {art_id}: {text}"
                
                self.articles.append({
                    "law_id": law_id,
                    "law_name": law_name,
                    "article_id": art_id,
                    "text": text,
                    "search_content": full_metadata_text
                })
                
        print(f"Tổng số Điều luật được lập chỉ mục: {len(self.articles)}")
        
        # 1. Khởi tạo BM25 (Sparse Index)
        # Sử dụng phương pháp tách từ đơn giản bằng khoảng trắng để tránh phụ thuộc thư viện phức tạp
        tokenized_corpus = [doc["search_content"].lower().split(" ") for doc in self.articles]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # 2. Khởi tạo FAISS (Dense Index)
        print("Đang mã hóa cơ sở dữ liệu luật thành vectors (Dense Embedding)...")
        corpus_texts = [doc["search_content"] for doc in self.articles]
        # Sử dụng show_progress_bar để theo dõi
        embeddings = self.embedding_model.encode(corpus_texts, show_progress_bar=True, batch_size=32)
        embeddings = np.array(embeddings).astype('float32')
        
        # Chuẩn hóa vector để tính Cosine Similarity bằng Inner Product trong FAISS
        faiss.normalize_L2(embeddings)
        
        self.dimension = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(self.dimension)
        self.faiss_index.add(embeddings)
        print("Đã hoàn thành đánh chỉ mục Vector.")

    def retrieve_sparse(self, query, top_k=50):
        """
        Tìm kiếm sử dụng thuật toán BM25 (Từ khóa chính xác).
        """
        tokenized_query = query.lower().split(" ")
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0: # Chỉ lấy các tài liệu có điểm khớp
                results.append((self.articles[idx], float(scores[idx])))
        return results

    def retrieve_dense(self, query, top_k=50):
        """
        Tìm kiếm sử dụng Vector Search (Ngữ nghĩa khái niệm).
        """
        query_vector = self.embedding_model.encode([query])
        query_vector = np.array(query_vector).astype('float32')
        faiss.normalize_L2(query_vector)
        
        scores, indices = self.faiss_index.search(query_vector, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append((self.articles[idx], float(score)))
        return results

    def reciprocal_rank_fusion(self, sparse_results, dense_results, k=60, top_n=30):
        """
        Hợp nhất kết quả tìm kiếm từ BM25 và Vector Search bằng thuật toán RRF (Reciprocal Rank Fusion).
        """
        rrf_scores = {}
        
        # Hàm trợ giúp để gán khóa duy nhất cho điều luật
        def get_key(art):
            return f"{art['law_id']}||{art['article_id']}"
            
        # Ánh xạ từ khóa về object gốc
        art_map = {}
        
        # Xử lý kết quả Sparse
        for rank, (art, _) in enumerate(sparse_results):
            key = get_key(art)
            art_map[key] = art
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            
        # Xử lý kết quả Dense
        for rank, (art, _) in enumerate(dense_results):
            key = get_key(art)
            art_map[key] = art
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            
        # Sắp xếp lại danh sách theo điểm RRF giảm dần
        sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_n]
        
        final_results = []
        for key in sorted_keys:
            final_results.append((art_map[key], rrf_scores[key]))
            
        return final_results

    def retrieve(self, query, top_k=30):
        """
        Hàm chính kết hợp toàn bộ pipeline tìm kiếm: Sparse + Dense -> RRF.
        """
        sparse_res = self.retrieve_sparse(query, top_k=top_k * 2)
        dense_res = self.retrieve_dense(query, top_k=top_k * 2)
        hybrid_res = self.reciprocal_rank_fusion(sparse_res, dense_res, top_n=top_k)
        return hybrid_res
