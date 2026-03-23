#!/usr/bin/env python3
import sys, json
from pathlib import Path
import pandas as pd
from voxlib import voxel_from_filename

def main():
    if len(sys.argv) != 4:
        print("usage: voxelize_one.py <input_csv> <row_index> <out_dir>", file=sys.stderr)
        sys.exit(2)

    in_csv = Path(sys.argv[1])
    idx = int(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_csv, header=0)
    if idx < 0 or idx >= len(df):
        # allow “extra” array indices safely
        return

    row = df.iloc[idx]
    fname = str(row.get('filename', ''))

    try:
        vox = voxel_from_filename(fname)
        payload = {"ok": True, "idx": idx, "filename": fname, "voxel": vox}
    except Exception as e:
        payload = {"ok": False, "idx": idx, "filename": fname, "error": str(e)}

    tmp = out_dir / f"part_{idx:07d}.json.tmp"
    fin = out_dir / f"part_{idx:07d}.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False))
    tmp.replace(fin)

if __name__ == "__main__":
    main()
