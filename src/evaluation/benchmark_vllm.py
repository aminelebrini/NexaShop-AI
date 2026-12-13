import csv
import os
import subprocess
import time
from pathlib import Path
from threading import Event, Thread

import torch
from openai import OpenAI
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
)

MODEL_PATH = "models/merged_model"
MODEL_NAME = os.getenv("MODEL_NAME", "models/merged_model")
PROMPTS = [
    "Where is my order? It was expected to arrive yesterday.",
    "I was charged twice for one purchase. How can I get a refund?",
    "How do I return a jacket that does not fit?",
]
SYSTEM_PROMPT = "You are a helpful e-commerce customer support assistant."


def summarize(engine, runs):
    return {
        "Engine": engine,
        "Latency_s": sum(run[0] for run in runs) / len(runs),
        "TTFT_s": sum(run[1] for run in runs) / len(runs),
        "Throughput_tok_s": sum(run[2] for run in runs) / sum(run[0] for run in runs),
        "Peak_VRAM_GB": max(run[3] for run in runs),
    }


def benchmark_transformers(tokenizer, model):
    runs = []
    for prompt in PROMPTS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        inputs = tokenizer(
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ),
            return_tensors="pt",
        ).to(model.device)
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        generation = Thread(
            target=model.generate,
            kwargs={
                **inputs,
                "streamer": streamer,
                "max_new_tokens": 128,
                "do_sample": False,
            },
        )
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        generation.start()
        first_token = None
        response = ""
        for text in streamer:
            if text and first_token is None:
                first_token = time.perf_counter()
            response += text
        generation.join()
        elapsed = time.perf_counter() - start
        if first_token is None:
            raise RuntimeError("Transformers produced no response tokens.")
        token_count = len(tokenizer.encode(response, add_special_tokens=False))
        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        runs.append((elapsed, first_token - start, token_count / elapsed, peak_vram))
    return summarize("Transformers", runs)


def gpu_memory_gb():
    memory_mib = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return max(int(value) for value in memory_mib.splitlines()) / 1024


def monitor_gpu_memory(stop, peak_vram, errors):
    while not stop.wait(0.1):
        try:
            peak_vram[0] = max(peak_vram[0], gpu_memory_gb())
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(error)
            stop.set()


def benchmark_vllm(tokenizer):
    client = OpenAI(
        base_url=os.getenv("VLLM_URL", "http://localhost:8000/v1"),
        api_key="EMPTY",
    )
    runs = []
    peak_vram = [gpu_memory_gb()]
    errors = []
    stop = Event()
    monitor = Thread(target=monitor_gpu_memory, args=(stop, peak_vram, errors))
    monitor.start()
    try:
        for prompt in PROMPTS:
            start = time.perf_counter()
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=128,
                temperature=0,
                stream=True,
            )
            first_token = None
            response = ""
            for chunk in stream:
                text = chunk.choices[0].delta.content or ""
                if text and first_token is None:
                    first_token = time.perf_counter()
                response += text
            elapsed = time.perf_counter() - start
            if first_token is None:
                raise RuntimeError("vLLM produced no response tokens.")
            token_count = len(tokenizer.encode(response, add_special_tokens=False))
            runs.append((elapsed, first_token - start, token_count / elapsed, 0))
    finally:
        stop.set()
        monitor.join()
    if errors:
        raise RuntimeError("Could not measure vLLM GPU memory.") from errors[0]
    result = summarize("vLLM", runs)
    result["Peak_VRAM_GB"] = peak_vram[0]
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to benchmark Transformers on the GPU.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    results = [
        benchmark_transformers(tokenizer, model),
        benchmark_vllm(tokenizer),
    ]
    with Path("benchmark_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Engine",
                "Latency_s",
                "TTFT_s",
                "Throughput_tok_s",
                "Peak_VRAM_GB",
            ],
        )
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
