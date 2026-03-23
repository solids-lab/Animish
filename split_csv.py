#!/usr/bin/env python3
import os
import argparse
import pandas as pd
import math

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Master CSV with a 'filename' column")
    p.add_argument("--outdir", default="chunks", help="Directory to write chunk CSVs")
    p.add_argument("--num_chunks", type=int, default=100)
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.input)
    n = len(df)
    chunk_size = math.ceil(n / args.num_chunks)

    print(f"Splitting {n} rows into {args.num_chunks} parts (~{chunk_size} each)")

    for i in range(args.num_chunks):
        lo = i * chunk_size
        hi = min(lo + chunk_size, n)
        if lo >= n:
            break
        out_path = os.path.join(args.outdir, f"part_{i:03d}.csv")
        df.iloc[lo:hi].to_csv(out_path, index=False)
        print(f"Wrote {hi - lo} rows → {out_path}")

if __name__ == "__main__":
    main()
