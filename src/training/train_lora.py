import json
import time
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from transformers import EarlyStoppingCallback

Model_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("models/lora_adapters")

def train_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Please check your GPU setup.")

    torch.cuda.reset_peak_host_memory_stats()
    start_time = time.perf_counter()

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(DATA_DIR / "train.jsonl"),
            "validation": str(DATA_DIR / "val.jsonl"),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(Model_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.model_max_length = 512

    model = AutoModelForCausalLM.from_pretrained(Model_ID, torch_dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=10,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=50,
        logging_first_step=True,
        log_level="info",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.model.print_trainable_parameters()
    trainer.train()

    final_path = OUTPUT_DIR / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))


    elapsed_min = round((time.perf_counter() - start_time) / 60, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    stats = {
        "method": "LoRA",
        "epochs": 10,
        "training_time_min": elapsed_min,
        "peak_vram_gb": peak_vram_gb,
        "log_history": trainer.state.log_history,
    }

    with open(OUTPUT_DIR / "training_logs.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\nLoRA terminé en {elapsed_min} min | Pic VRAM : {peak_vram_gb} Go")
    print(f"Adaptateurs sauvegardés dans : {final_path}")
    
    return True