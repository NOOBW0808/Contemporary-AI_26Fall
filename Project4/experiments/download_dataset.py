"""Prepare the original Multi30k splits once. Never replace existing data."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset, load_from_disk

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "multi30k")
    path = parser.parse_args().data.resolve()
    plan = json.loads(Path(__file__).with_name("plan.json").read_text(encoding="utf-8"))
    existing = path.exists()
    if existing:
        data = load_from_disk(str(path))
    else:
        data = load_dataset(plan["dataset"], revision=plan["revision"])
    sizes = {name: len(split) for name, split in data.items()}
    if sizes != {"train": 29000, "validation": 1014, "test": 1000}:
        raise ValueError(f"Unexpected split sizes: {sizes}")
    if any(not {"de", "en"}.issubset(split.column_names) for split in data.values()):
        raise ValueError("Expected de and en fields")
    if not existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        data.save_to_disk(str(path))
    print("Checked" if existing else "Saved", path, sizes)


if __name__ == "__main__":
    main()
