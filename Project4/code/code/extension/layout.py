"""Shared result paths for the published archive and independent workspaces."""
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-L", "BERTScore-F1")
REPEATS = ("luong_raw", "luong_scaled", "gru", "pre")


@dataclass(frozen=True)
class Results:
    work: Path | None = None

    def __post_init__(self):
        if self.work is not None:
            root = self.work.resolve()
            if root.is_relative_to(ROOT / "results"):
                raise ValueError("Choose a workspace outside the published results")
            object.__setattr__(self, "work", root)

    @property
    def root(self):
        return self.work or ROOT / "results"

    @property
    def base(self):
        return self.root / "full" if self.work else self.root

    @property
    def runs(self):
        return self.base if self.work else self.base / "runs"

    @property
    def extension(self):
        return self.root / ("evaluation" if self.work else "extension")

    @property
    def controls(self):
        return self.root / ("control_results" if self.work else "controls")

    def selected(self):
        # Old run lists contain absolute paths. Only use the local run name.
        paths = json.loads((self.base / "selected_runs.json").read_text(encoding="utf-8-sig"))
        return {name: [self.runs / run_name(p) for p in entries] for name, entries in paths.items()}


def run_name(path):
    name = path.replace("\\", "/").split("/")[-1]
    if name in ("", ".", "..") or ":" in name:
        raise ValueError(f"Invalid run name: {path}")
    return name


def result_arguments(parser, stage):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--work", type=Path, help="Read all groups from one unified workspace")
    group.add_argument("--out", type=Path, help="Legacy standalone output with archived comparisons")
    args = parser.parse_args()
    paths = Results(args.work)
    if args.out is None:
        args.out = getattr(paths, stage)
    elif not getattr(args,"standalone",False) and args.out.resolve() != getattr(paths, stage):
        print("Standalone mode: comparison inputs come from the published archive.")
    return args, paths
