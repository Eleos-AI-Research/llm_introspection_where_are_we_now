"""Access to Macar et al.'s introspection-mechanisms code (pinned + patched by third_party/setup_introspection_mechanisms.sh).

    from introspection import im
    im.setup()                       # puts src/ and experiments/ on sys.path
    ev = im.experiment("03f_dpo_mechanism_ablation")
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "introspection-mechanisms"


def setup():
    if not ROOT.exists():
        raise RuntimeError(f"{ROOT} missing: run third_party/setup_introspection_mechanisms.sh")
    for p in (ROOT / "src", ROOT / "experiments"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def experiment(name):
    setup()
    return importlib.import_module(name)
