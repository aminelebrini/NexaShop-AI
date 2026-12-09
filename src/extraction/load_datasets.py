from datasets import load_dataset
import pandas as pd
from pathlib import Path

def load_datasets():

    data_raw_path = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    print("Saving to:", data_raw_path)
    data_raw_path.mkdir(parents=True, exist_ok=True)

    # print(f"Loading datasets from: {data_raw_path}")


    data_sets = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")

    data_frame = pd.DataFrame(data_sets["train"])

    data_frame.to_csv(data_raw_path / "bitext_customer_support_llm_chatbot_training_dataset.csv", index=False)    

    print(data_frame.head())
    print("=="*50)
    print(data_frame.info())
    print("=="*50)
    print(data_frame.dtypes)
    print("=="*50)
    print("statistical summary:")
    print(data_frame.describe())
    print("=="*50)
    print(data_frame.columns)
    print("=="*50)
    print(data_frame.shape)
    print("=="*50)
    print(data_frame.isnull().sum())
    print("=="*50)
    print(data_frame.duplicated().sum())
    print("=="*50)
    print(data_frame.duplicated(subset=["instruction", "response"]).sum())
    print("=="*50)
    print("duplicate is ",  data_frame.duplicated(subset=["instruction"]).sum())
    print("=="*50)
    print("duplicate is ",  data_frame.duplicated(subset=["response"]).sum())
    print("=="*50)
    print(data_frame["category"].value_counts())
    print("=="*50)
    print(data_frame["intent"].value_counts())
    print("=="*50)

