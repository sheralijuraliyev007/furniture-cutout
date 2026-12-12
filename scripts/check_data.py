from pathlib import Path

# project root = parent of the scripts/ folder
ROOT = Path(__file__).resolve().parent.parent
root = ROOT / "data" / "DIS5K"
print("Looking in:", root)

for split in sorted(p for p in root.iterdir() if p.is_dir()):
    print(f"\n{split.name}")
    for sub in sorted(p for p in split.iterdir() if p.is_dir()):
        files = [f for f in sub.iterdir() if f.is_file()]
        exts = sorted({f.suffix.lower() for f in files})
        print(f"  {sub.name}: {len(files)} files, extensions {exts}")
        if files:
            print(f"    example: {files[0].name}")