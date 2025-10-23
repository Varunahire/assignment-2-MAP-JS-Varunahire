#!/usr/bin/env python3
import argparse, pandas as pd, json

def valid_row(row):
    # distribution must be a JSON object mapping strings -> floats summing ~1
    try:
        dist = json.loads(row["distribution"])
        if not isinstance(dist, dict) or not dist:
            return False, "distribution not a JSON object with entries"
        if not all(isinstance(k, str) for k in dist.keys()):
            return False, "keys in distribution must be strings (options)"
        vals = list(dist.values())
        if not all(isinstance(v, (int, float)) for v in vals):
            return False, "probabilities must be numeric"
        s = sum(float(v) for v in vals)
        if abs(s - 1.0) > 1e-6:
            return False, f"probabilities sum to {s:.8f}, not 1.0"
    except Exception as e:
        return False, f"bad distribution JSON: {e}"

    try:
        supports = json.loads(row["supports"])
        if not isinstance(supports, list):
            return False, "supports must be a JSON array"
        unique = len(set(map(str, supports)))
        if unique < 100:
            return False, f"supports has {unique} unique IDs, needs exactly 100"
    except Exception as e:
        return False, f"bad supports JSON: {e}"

    return True, ""

def main():
    ap = argparse.ArgumentParser(description="Validate assignment CSV (columns & schema)")
    ap.add_argument("csv_path")
    args = ap.parse_args()

    df = pd.read_csv(args.csv_path)
    required_cols = ["question", "distribution", "supports"]
    if list(df.columns) != required_cols:
        raise SystemExit(f"Columns must be exactly {required_cols}, got {list(df.columns)}")

    for i, row in df.iterrows():
        ok, msg = valid_row(row)
        if not ok:
            raise SystemExit(f"Row {i} invalid: {msg}")

    print("[validate] CSV looks valid ✔")

if __name__ == "__main__":
    main()
