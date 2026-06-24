import os

# Cấu hình đường dẫn hệ thống
BASE_DIR = r"D:\PROJECTS\LegalAIAssistant"

# Thư mục dữ liệu nguồn
DATA_DIR = os.path.join(BASE_DIR, "data")
ALQAC_DIR = os.path.join(DATA_DIR, "ALQAC")

# File dữ liệu đầu vào và kết quả đầu ra của cuộc thi
TEST_INPUT_FILE = os.path.join(DATA_DIR, "R2AIStage1DATA.json")
OUTPUT_RESULT_FILE = os.path.join(DATA_DIR, "results.json")

# Định nghĩa các mô hình sử dụng trong pipeline
BASE_LLM_MODEL = "Viet-Mistral/Vistral-7B-Chat"
EMBEDDING_MODEL_NAME = "AITeamVN/Vietnamese_Embedding_v2"
RERANKER_MODEL_NAME = "namdp-ptit/ViRanker"

# Thư mục lưu checkpoint sau khi huấn luyện xong
OUTPUT_MODEL_DIR = os.path.join(BASE_DIR, "results", "vistral-lora-legal")

# Tham số cấu hình QLoRA & SFT (Tối ưu cho RTX 3050 6GB local)
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# Siêu tham số huấn luyện (Huấn luyện local)
LOCAL_BATCH_SIZE = 1
LOCAL_GRADIENT_ACCUMULATION = 8
LOCAL_EPOCHS = 1
LOCAL_LEARNING_RATE = 2e-4
LOCAL_MAX_SEQ_LENGTH = 1024

# Siêu tham số huấn luyện (Huấn luyện Kaggle - T4x2 GPU)
KAGGLE_BATCH_SIZE = 4
KAGGLE_GRADIENT_ACCUMULATION = 4
KAGGLE_EPOCHS = 3
KAGGLE_LEARNING_RATE = 2e-4
KAGGLE_MAX_SEQ_LENGTH = 2048
