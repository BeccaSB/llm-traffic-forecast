"""Download the Azure LLM inference trace (code service, 1 week) and count per minute.

Source: Azure Public Dataset, AzureLLMInferenceDataset2024 (CC-BY).
https://github.com/Azure/AzurePublicDataset
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/"
       "dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv")


def per_minute(source, chunksize=1_000_000):
    """Aggregate raw request rows into requests and tokens per minute."""
    parts = []
    for chunk in pd.read_csv(source, chunksize=chunksize):
        # The first 16 characters are "YYYY-MM-DD HH:MM" (timestamps are UTC).
        minute = chunk["TIMESTAMP"].str.slice(0, 16)
        parts.append(chunk.groupby(minute).agg(
            requests=("TIMESTAMP", "size"),
            context_tokens=("ContextTokens", "sum"),
            generated_tokens=("GeneratedTokens", "sum")))
    out = pd.concat(parts).groupby(level=0).sum()
    out.index = pd.to_datetime(out.index)
    out = out.asfreq("min")  # keep gaps visible as NaN, do not invent zeros
    out["tokens"] = out["context_tokens"] + out["generated_tokens"]
    out.index.name = "minute"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="data/raw_code_1week.csv")
    p.add_argument("--out", default="data/per_minute.csv")
    a = p.parse_args()
    raw = Path(a.raw)
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading about 700 MB ...")
        tmp = raw.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(raw)
    df = per_minute(raw)
    df.to_csv(a.out)
    print(f"{len(df)} minutes, {int(df.requests.isna().sum())} missing, "
          f"{int(df.requests.sum())} requests -> {a.out}")


if __name__ == "__main__":
    main()
