import os
import argparse
import torch
import sys
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Kiểm tra phiên bản thư viện trl để hỗ trợ SFTConfig hoặc TrainingArguments
try:
    from trl import SFTTrainer, SFTConfig
    HAS_SFT_CONFIG = True
except ImportError:
    from trl import SFTTrainer
    HAS_SFT_CONFIG = False

# Cập nhật sys.path để import được config và data_utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as config
from src.data_utils import load_alqac_corpus, load_alqac_qa_pairs, LegalSFTDataset

# Cấu hình UTF-8 cho console để in tiếng Việt không bị lỗi trên Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass

def train(args):
    # 1. Xác định cấu hình chạy (Local vs Kaggle)
    if args.kaggle:
        print("Đang khởi động huấn luyện với cấu hình Kaggle (GPU T4x2)...")
        batch_size = config.KAGGLE_BATCH_SIZE
        grad_accumulation = config.KAGGLE_GRADIENT_ACCUMULATION
        epochs = config.KAGGLE_EPOCHS
        max_seq_length = config.KAGGLE_MAX_SEQ_LENGTH
        lr = config.KAGGLE_LEARNING_RATE
        compute_dtype = torch.float16
        use_fp16 = True
        use_bf16 = False
    else:
        print("Đang khởi động huấn luyện với cấu hình Local (RTX 3050 6GB)...")
        batch_size = config.LOCAL_BATCH_SIZE
        grad_accumulation = config.LOCAL_GRADIENT_ACCUMULATION
        epochs = config.LOCAL_EPOCHS
        max_seq_length = config.LOCAL_MAX_SEQ_LENGTH
        lr = config.LOCAL_LEARNING_RATE
        compute_dtype = torch.bfloat16
        use_fp16 = False
        use_bf16 = True

    # Ghi đè tham số nếu được truyền trực tiếp từ dòng lệnh
    if args.epochs:
        epochs = args.epochs
    if args.batch_size:
        batch_size = args.batch_size

    # 2. Đọc và chuẩn bị dữ liệu huấn luyện
    dataset_runs = []
    if args.data_year.lower() == "all":
        # Danh sách các năm dữ liệu cần kết hợp
        target_dirs = [
            ("ALQAC_2023", "train.json"),
            ("ALQAC_2024", "train.json"),
            ("ALQAC_2025", "train.json"),
            (os.path.join("additional_data", "ALQAC_2022_training_data"), "question.json")
        ]
        
        for sub_dir, qa_filename in target_dirs:
            full_path = os.path.join(config.ALQAC_DIR, sub_dir)
            if os.path.exists(full_path):
                print(f"Đang đọc dữ liệu từ: {full_path}...")
                corp = load_alqac_corpus(full_path)
                qa_path = os.path.join(full_path, qa_filename)
                qa_list = load_alqac_qa_pairs(qa_path)
                if qa_list and corp:
                    dataset_runs.append((qa_list, corp))
            else:
                print(f"Cảnh báo: Không tìm thấy thư mục {full_path}, bỏ qua.")
    else:
        # Load đơn lẻ theo chỉ định của người dùng
        alqac_year_dir = os.path.join(config.ALQAC_DIR, args.data_year)
        if not os.path.exists(alqac_year_dir):
            print(f"Lỗi: Không tìm thấy thư mục dữ liệu tại: {alqac_year_dir}")
            print("Hãy đảm bảo bạn đã chạy download_alqac.py để tải dữ liệu về máy trước.")
            return
            
        print(f"Đang đọc dữ liệu từ: {alqac_year_dir}...")
        corpus = load_alqac_corpus(alqac_year_dir)
        train_qa_path = os.path.join(alqac_year_dir, "train.json")
        qa_pairs = load_alqac_qa_pairs(train_qa_path)
        dataset_runs = [(qa_pairs, corpus)]
        
    # Tính tổng số câu hỏi huấn luyện ban đầu
    total_initial_qa = sum(len(run[0]) for run in dataset_runs)
    print(f"Tổng số cặp QA huấn luyện ban đầu: {total_initial_qa}")

    # 3. Khởi tạo Tokenizer
    print(f"Đang tải Tokenizer: {config.BASE_LLM_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_LLM_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # Khuyến nghị cho mô hình decoder-only

    # 4. Khởi tạo Mô hình gốc với cấu hình nén 4-bit (QLoRA)
    print(f"Đang tải LLM ở định dạng 4-bit: {config.BASE_LLM_MODEL}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True
    )
    
    # Hỗ trợ phân bổ tài nguyên tự động cho GPU đơn (local) hoặc đa GPU (Kaggle)
    device_map = "auto"
    if args.kaggle and torch.cuda.device_count() > 1:
        # Nếu ở Kaggle chạy đa GPU, device_map="auto" sẽ phân phối tự động
        pass
        
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_LLM_MODEL,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
        dtype=compute_dtype
    )
    
    # Chuẩn bị mô hình cho huấn luyện kbit (QLoRA)
    model = prepare_model_for_kbit_training(model)

    # 5. Cấu hình LoRA Adapter
    peft_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM"
    )
    # Để SFTTrainer tự động bọc model bằng peft_config

    # 6. Chuẩn bị Dataset dạng PyTorch
    print("Đang định dạng và token hóa dữ liệu...")
    train_dataset = LegalSFTDataset(dataset_runs, None, tokenizer, max_length=max_seq_length)
    if args.max_samples:
        train_dataset.examples = train_dataset.examples[:args.max_samples]
        print(f"Giới hạn dữ liệu huấn luyện ở mức {args.max_samples} mẫu để chạy thử.")
    print(f"Số lượng ví dụ huấn luyện thực tế sau khi lọc: {len(train_dataset)}")

    # 7. Thiết lập tham số huấn luyện (Training Arguments)
    import inspect
    args_dict = {
        "output_dir": config.OUTPUT_MODEL_DIR,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accumulation,
        "learning_rate": lr,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "logging_steps": 2,
        "save_steps": 20,
        "save_total_limit": 2,
        "optim": "paged_adamw_8bit",
        "report_to": "none",
        "max_steps": args.max_steps if args.max_steps else -1
    }

    sft_config_sig = inspect.signature(SFTConfig.__init__) if HAS_SFT_CONFIG else None
    sft_trainer_sig = inspect.signature(SFTTrainer.__init__)

    # Kiểm tra xem dataset_text_field có thuộc SFTConfig hay không (TRL mới di chuyển nó vào đây)
    trainer_dataset_text_field = None
    if HAS_SFT_CONFIG and "dataset_text_field" in sft_config_sig.parameters:
        args_dict["dataset_text_field"] = "text"
    elif "dataset_text_field" in sft_trainer_sig.parameters:
        trainer_dataset_text_field = "text"

    if HAS_SFT_CONFIG:
        print("Sử dụng SFTConfig (TRL phiên bản mới)...")
        # Kiểm tra xem max_seq_length hoặc max_length có thuộc tham số khởi tạo của SFTConfig hay không
        if "max_length" in sft_config_sig.parameters:
            args_dict["max_length"] = max_seq_length
            training_args = SFTConfig(**args_dict)
            trainer_max_seq_length = None
        elif "max_seq_length" in sft_config_sig.parameters:
            args_dict["max_seq_length"] = max_seq_length
            training_args = SFTConfig(**args_dict)
            trainer_max_seq_length = None
        else:
            training_args = SFTConfig(**args_dict)
            trainer_max_seq_length = max_seq_length
    else:
        print("Sử dụng TrainingArguments (TRL phiên bản cũ)...")
        training_args = TrainingArguments(**args_dict)
        trainer_max_seq_length = max_seq_length

    # 8. Khởi tạo và chạy SFTTrainer
    print("Đang khởi tạo SFTTrainer...")
    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
        "args": training_args,
    }
    
    # Kiểm tra chữ ký hàm SFTTrainer để xác định đối số truyền vào (tokenizer vs processing_class)
    if "processing_class" in sft_trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
        
    if trainer_max_seq_length is not None:
        trainer_kwargs["max_seq_length"] = trainer_max_seq_length
        
    if trainer_dataset_text_field is not None:
        trainer_kwargs["dataset_text_field"] = trainer_dataset_text_field
        
    trainer = SFTTrainer(**trainer_kwargs)

    print("Bắt đầu huấn luyện...")
    trainer.train()
    
    # 9. Lưu mô hình (LoRA Adapter weights)
    print(f"Đang lưu mô hình LoRA tại: {config.OUTPUT_MODEL_DIR}...")
    trainer.model.save_pretrained(config.OUTPUT_MODEL_DIR)
    tokenizer.save_pretrained(config.OUTPUT_MODEL_DIR)
    print("Hoàn thành huấn luyện!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script huấn luyện LoRA cho Legal AI Agent (Vistral-7B)")
    parser.add_argument("--kaggle", action="store_true", help="Chạy trên môi trường Kaggle (sử dụng 2x GPU T4)")
    parser.add_argument("--epochs", type=float, default=None, help="Số lượng epochs chạy huấn luyện")
    parser.add_argument("--batch_size", type=int, default=None, help="Kích thước batch_size trên mỗi thiết bị")
    parser.add_argument("--max_steps", type=int, default=None, help="Giới hạn tối đa số bước chạy (tiện cho test nhanh)")
    parser.add_argument("--max_samples", type=int, default=None, help="Giới hạn tối đa số lượng dòng dữ liệu dùng để huấn luyện")
    parser.add_argument("--data_year", type=str, default="ALQAC_2024", help="Chọn năm dữ liệu trong ALQAC (ALQAC_2023, ALQAC_2024, ALQAC_2025, hoặc 'all' để gộp tất cả dữ liệu từ 2022-2025)")
    
    args = parser.parse_args()
    train(args)
