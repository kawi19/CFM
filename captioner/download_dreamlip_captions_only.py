import argparse
import csv
import json
import os
import sqlite3
import sys
import tarfile
from huggingface_hub import hf_hub_download

KEYS = ["longIB_captions", "longSV_captions", "longLLA_captions"]


def download_csv(out):
	return hf_hub_download(
		"qidouxiong619/dreamlip_long_captions", "cc12m_3long_3short_1raw_captions_url.csv",
		repo_type="dataset", local_dir=out)


def build_index(csv_path, db_path):
	csv.field_size_limit(sys.maxsize)
	db = sqlite3.connect(db_path)
	db.execute("PRAGMA journal_mode=OFF")
	db.execute("PRAGMA synchronous=OFF")
	db.execute("CREATE TABLE IF NOT EXISTS captions (url TEXT PRIMARY KEY, captions TEXT)")
	with open(csv_path, newline="") as f:
		db.executemany("INSERT OR IGNORE INTO captions VALUES (?, ?)",
			((r["Image Path"], json.dumps({k: r[k] for k in KEYS})) for r in csv.DictReader(f)))
	db.commit()
	db.close()


def count_matches(shard, db_path):
	db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
	with tarfile.open(shard) as t:
		urls = [json.load(t.extractfile(m))["url"] for m in t if m.name.endswith(".json")]
	return sum(db.execute("SELECT 1 FROM captions WHERE url = ?", (u,)).fetchone() is not None for u in urls), len(urls)


if __name__ == "__main__":
	p = argparse.ArgumentParser()
	p.add_argument("--cc12m_dir", type=str)
	p.add_argument("--out", type=str)
	args = p.parse_args()

	os.makedirs(args.out, exist_ok=True)
	db_path = os.path.join(args.out, "dreamlip_captions.sqlite")
	build_index(download_csv(args.out), db_path)
	shard = os.path.join(args.cc12m_dir, sorted(s for s in os.listdir(args.cc12m_dir) if s.endswith(".tar"))[0])
	hits, n = count_matches(shard, db_path)
	print(f"{hits}/{n} samples of {shard} have DreamLIP captions")
	print(f"Train with: DATA_DIR={args.cc12m_dir} CAPTIONS_DB={db_path} bash train_captioner.sh")
