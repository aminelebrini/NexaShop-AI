import pandas as pd
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

SYSTEM_PROMPT = (
    "You are a helpful e-commerce customer support assistant. "
    "Answer user requests clearly, politely, and accurately regarding orders, "
    "payments, refunds, deliveries, and account management."
)

def format_row(row):

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": row["instruction"]},
        {"role": "assistant", "content": row["response"]}
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

def prepare_chat_template(df : pd.DataFrame):

    dataframe = df.copy()
    dataframe["text"] = dataframe.apply(format_row, axis=1)
    dataframe["token_len"] = dataframe["text"].apply(lambda x: len(tokenizer.encode(x)))

    print("=== Exemple formaté ===")
    print(dataframe["text"].iloc[0])
    print("\n=== Distribution token_len ===")
    print(dataframe["token_len"].describe(percentiles=[0.90, 0.95, 0.99]).round(2))

    return dataframe


