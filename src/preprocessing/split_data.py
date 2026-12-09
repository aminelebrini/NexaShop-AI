from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
def split_save_data(df: pd.DataFrame):
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    out_path = PROJECT_ROOT / "data" / "processed"
    splited_data_path = out_path / "splited"
    splited_data_path.mkdir(parents=True, exist_ok=True)

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df , test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    
    train_df.to_json(splited_data_path / "train.jsonl", orient="records", lines=True, force_ascii=False)
    val_df.to_json(splited_data_path / "val.jsonl", orient="records", lines=True, force_ascii=False)
    test_df.to_json(splited_data_path / "test.jsonl", orient="records", lines=True, force_ascii=False)

    print(f"Sauvegardé dans : {splited_data_path}")
    return train_df, val_df, test_df