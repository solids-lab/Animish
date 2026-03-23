import os
import pandas as pd

# folder where your 100 CSVs are
FOLDER = r"./outputs_chunks"
# output file
OUT_CSV = r"./filetracker_poisoned_voxelized.csv"

frames = []
text=open("merges_csv_file.txt",'w')
for fname in os.listdir(FOLDER):
    if fname.lower().endswith(".csv"):
        fpath = os.path.join(FOLDER, fname)
        df = pd.read_csv(fpath)
        df.drop(["_1","_2"],axis=1,inplace=True)
        frames.append(df)
        text.write(f"appended {fname}")

# concat all, reset index
merged = pd.concat(frames, ignore_index=True)
text.close()
# write to disk
merged.to_csv(OUT_CSV, index=False)
