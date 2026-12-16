"""Download Sber's Multimodal Banking Dataset (CC-BY-4.0) from Hugging Face.

MBD-mini is published as .tar.gz archives. This script downloads detail.tar.gz,
targets.tar.gz and client_split.tar.gz (skips the ptls copy) and extracts only the
transaction table, targets and client split (geo/dialog are skipped unless asked).

  python scripts/download.py                 # MBD-mini (laptop default)
  python scripts/download.py --full          # full MBD (detail.tar.gz alone is 38 GB)
"""
import argparse
import os
import tarfile

from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true")
ap.add_argument("--with-geo", action="store_true")
ap.add_argument("--with-dialog", action="store_true")
ap.add_argument("--out", default="data/raw")
args = ap.parse_args()

repo = "ai-lab/MBD" if args.full else "ai-lab/MBD-mini"
dest = f"{args.out}/{repo.split('/')[1]}"
os.makedirs(dest, exist_ok=True)


def wanted(name):
    n = name.lower()
    if "geo" in n and not args.with_geo:
        return False
    if "dialog" in n and not args.with_dialog:
        return False
    return True


for fn in ["client_split.tar.gz", "targets.tar.gz", "detail.tar.gz"]:
    p = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", local_dir=dest)
    print("downloaded", p, f"{os.path.getsize(p)/1e9:.2f} GB", flush=True)
    stem = fn.replace(".tar.gz", "")
    marker = os.path.join(dest, f".extracted_{stem}")
    if os.path.exists(marker):
        continue
    with tarfile.open(p) as tf:
        members = [m for m in tf if wanted(m.name)]
        tf.extractall(dest, members=members, filter="data")  # "data" filter blocks path traversal
    open(marker, "w").write("ok")
    print("extracted", fn, f"({len(members)} members)", flush=True)
print("done ->", dest)
print("next: python scripts/inspect_data.py", dest)
