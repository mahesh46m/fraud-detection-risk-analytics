"""Download the ULB/Worldline credit-card fraud dataset from OpenML and save CSV.

Source: OpenML dataset 1597 ("creditcard"). Real transactions by European
cardholders, two days in September 2013; 492 frauds out of 284,807 rows.
Features V1-V28 are PCA components (the raw features are confidential);
Time and Amount are real. See README for the citation.
"""
import os

import pandas as pd
import requests

URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
RAW_DIR = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    arff_path = os.path.join(RAW_DIR, "creditcard.arff")
    csv_path = os.path.join(RAW_DIR, "creditcard.csv")
    print(f"Downloading {URL} (~150 MB) ...")
    resp = requests.get(URL, timeout=600)
    resp.raise_for_status()
    with open(arff_path, "wb") as f:
        f.write(resp.content)

    names, nskip = [], 0
    with open(arff_path) as f:
        for line in f:
            nskip += 1
            if line.startswith("@attribute"):
                names.append(line.split()[1])
            elif line.lower().startswith("@data"):
                break
    df = pd.read_csv(arff_path, header=None, names=names, skiprows=nskip)
    # the ARFF quotes the class label; normalize to 0/1 int
    df["Class"] = df["Class"].astype(str).str.strip("'").astype(int)
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df):,} rows to {csv_path}; frauds: {int(df['Class'].sum())}")


if __name__ == "__main__":
    main()
