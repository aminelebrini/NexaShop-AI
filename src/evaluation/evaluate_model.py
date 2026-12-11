import gc
import torch
import evaluate
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(model_id: str, adapter_dir: str | None = None, load_4bit: bool = False):
    bnb = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if load_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        torch_dtype=None if load_4bit else torch.bfloat16,
        device_map="auto",
    )
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    return model


def evaluate_model(model_id: str, name: str, adapter_dir: str | None, load_4bit: bool, system_prompt: str, test_df):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bleu = evaluate.load("sacrebleu")
    rouge = evaluate.load("rouge")
    bert = evaluate.load("bertscore")

    model = load_model(model_id, adapter_dir, load_4bit)
    model.eval()

    predictions = []
    for inst in test_df["instruction"]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": inst},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=True,
                temperature=0.2,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        predictions.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())

    references = test_df["response"].tolist()
    f1_scores = bert.compute(predictions=predictions, references=references, lang="en")["f1"]

    scores = {
        "Modèle": name,
        "bleu": round(bleu.compute(predictions=predictions, references=[[r] for r in references])["score"], 2),
        "rouge1": round(rouge.compute(predictions=predictions, references=references)["rouge1"], 4),
        "rougeL": round(rouge.compute(predictions=predictions, references=references)["rougeL"], 4),
        "bertscore": round(sum(f1_scores) / len(f1_scores), 4),
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return scores, predictions