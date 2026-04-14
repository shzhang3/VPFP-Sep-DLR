from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vpfp_dlr.experiments.first_order import run_all as run_first_order
from vpfp_dlr.experiments.second_order import run_all as run_second_order
from vpfp_dlr.experiments.mixed_regime import run_experiment as run_mixed
from vpfp_dlr.experiments.bump_on_tail import run_experiment as run_bump


if __name__ == "__main__":
    config_dir = Path("configs/paper")
    run_first_order(config_dir, verbose=True)
    run_second_order(config_dir, verbose=True)
    run_mixed(config_dir / "mixed_regime.json", verbose=True)
    run_bump(config_dir / "bump_on_tail.json", verbose=True)
