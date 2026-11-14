"""
Convert the raw SNAP Facebook ego-network edge list into the CSV format
expected by src.data_loader.load_from_csv.
Source: https://snap.stanford.edu/data/ego-Facebook.html (facebook_combined.txt)
Run: python prepare_facebook_data.py
"""

import pandas as pd

SRC = "data/facebook_combined.txt"
DST = "data/facebook.csv"


def main():
    df = pd.read_csv(SRC, sep=" ", header=None, names=["source", "target"])
    df.to_csv(DST, index=False)
    print(f"Converted {SRC} -> {DST} ({len(df)} edges, header row included)")


if __name__ == "__main__":
    main()
