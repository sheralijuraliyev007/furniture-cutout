import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
manifest_path = ROOT / 'data' / 'DIS5K_noisy' / 'manifest.csv'


with open(manifest_path) as f:
    rows = list(csv.DictReader(f))  

for split in ["DIS-TR", "DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]:
    buckets = Counter(r['bucket'] for r in rows if r['split'] == split)
    print(split, dict(buckets))


