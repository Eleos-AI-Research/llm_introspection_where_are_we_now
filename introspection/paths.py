"""Repository paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"


def ensure_parent(path) -> None:
    """Create the directory that will hold `path` (an output file), if needed."""
    Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)
