from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vpfp_dlr.experiments.second_order import run_all


if __name__ == "__main__":
    run_all(Path("configs/paper"), verbose=True)
