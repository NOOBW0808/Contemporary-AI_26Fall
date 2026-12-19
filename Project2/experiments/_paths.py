"""Locations shared by the experiment entry points."""

import hashlib
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS.parent
ALGORITHMS = PROJECT_ROOT / "src" / "search"
RESULTS = PROJECT_ROOT / "results"
REPRODUCED = PROJECT_ROOT / "results_reproduced"


def source_hashes(*files: Path) -> dict[str, str]:
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
