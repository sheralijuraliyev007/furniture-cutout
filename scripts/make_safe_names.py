from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "DIS5K"

SPLITS = ["DIS-TR", "DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]

renamed = 0
for split in SPLITS:
    for sub in ["im", "gt"]:
        d = DATA / split / sub
        if not d.exists():
            continue
        for f in list(d.iterdir()):
            if not f.is_file():
                continue
            if "#" in f.name:
                new_name = f.name.replace("#", "__")
                f.rename(f.with_name(new_name))
                renamed += 1

print(f"Renamed {renamed} files")