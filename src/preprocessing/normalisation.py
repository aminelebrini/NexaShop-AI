import re
import unicodedata
import pandas as pd

def normalisation(text: str):

    text = unicodedata.normalize('NFKD', str(text))
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalise_dataframe(df: pd.DataFrame):

    dataframe = df.copy()

    dataframe = dataframe.drop_duplicates(subset=["instruction", "response"]).reset_index(drop=True)
    dataframe = dataframe.dropna(subset=["instruction", "response"])

    dataframe["instruction"] = dataframe["instruction"].apply(normalisation)
    dataframe["response"] = dataframe["response"].apply(normalisation)

    dataframe = dataframe[(dataframe["instruction"] != "") & (dataframe["response"] != "")]

    return dataframe