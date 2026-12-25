"""Optional dependency-light runner for an exact, fingerprinted Multi30k export."""
import argparse
from importlib.machinery import ModuleSpec
import json
from pathlib import Path
import runpy
import sys
import types


class Split(dict):
    def __len__(self):
        return len(self["en"])

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return {k: v[key] for k, v in self.items()}
        return super().__getitem__(key)


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: Split(v) for k, v in data.items()}


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from datasets import load_from_disk
        raw = load_from_disk(sys.argv[2])
        Path(sys.argv[3]).write_text(json.dumps({k: {c:list(v[c]) for c in ("de","en")}
                                                 for k,v in raw.items()}, ensure_ascii=False), encoding="utf-8")
    else:
        script = Path(__file__).with_name(sys.argv[1]+".py")
        sys.argv = [str(script), "--data", "pairs.json", *sys.argv[2:]]
        loader = types.ModuleType("datasets")
        loader.__spec__ = ModuleSpec("datasets", loader=None)
        loader.load_from_disk = load
        sys.modules["datasets"] = loader
        runpy.run_path(str(script), run_name="__main__")
