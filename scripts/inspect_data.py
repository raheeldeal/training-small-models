"""Print every parquet file's schema and a few rows, so we can confirm column names before preparing."""
import glob
import os
import sys

import pyarrow.parquet as pq

root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
files = sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True))
dirs = {}
for f in files:
    dirs.setdefault(os.path.dirname(f), []).append(f)
for d, fs in dirs.items():
    size = sum(os.path.getsize(f) for f in fs) / 1e9
    pf = pq.ParquetFile(fs[0])
    print(f"\n== {d}  ({len(fs)} files, {size:.2f} GB, ~{pf.metadata.num_rows:,} rows in first file)")
    print(pf.schema_arrow)
    print(pf.read_row_group(0).slice(0, 3).to_pandas().to_string()[:1500])
