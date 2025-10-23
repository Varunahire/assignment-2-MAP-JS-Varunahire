#!/usr/bin/env python3
import argparse, pandas as pd

def main():
    ap = argparse.ArgumentParser(description="Concatenate dev + test submissions safely")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df_dev = pd.read_csv(args.dev)
    df_test = pd.read_csv(args.test)
    # Keep schema exactly: question, distribution, supports
    merged = pd.concat([df_dev, df_test], ignore_index=True)
    # Ensure no duplicate question rows (rare). If duplicates exist, keep first occurrence.
    merged = merged.drop_duplicates(subset=["question"], keep="first")
    merged.to_csv(args.out, index=False)
    print(f"[merge] wrote {args.out} with {len(merged)} rows")

if __name__ == "__main__":
    main()
