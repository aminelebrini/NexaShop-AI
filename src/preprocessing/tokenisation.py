import pandas as pd
from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

def tokenisation_dataframe(df: pd.DataFrame):

    dataframe = df.copy()

    sample = dataframe["instruction"].iloc[0]

    classique_token = sample.split()
    subword_token =  tokenizer.tokenize(sample)
    tokens_ids = tokenizer.encode(sample, add_special_tokens=True)

    print("Texte original     :", sample)
    print("Classique (mots)   :", classique_token, "->", len(classique_token))
    print("Sous-mots (Qwen)   :", subword_token, "->", len(subword_token))
    print("IDs numériques     :", tokens_ids)
    print("Décodage           :", tokenizer.decode(tokens_ids))
    print("Taille vocabulaire :", tokenizer.vocab_size)
    print("Tokens spéciaux    :", tokenizer.special_tokens_map)

