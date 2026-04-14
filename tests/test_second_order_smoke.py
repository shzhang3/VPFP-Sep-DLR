from __future__ import annotations

import numpy as np

from vpfp_dlr.config import SimulationConfig
from vpfp_dlr.problems import initialize_second_order_equilibrium
from vpfp_dlr.solvers.second_order import run_low_rank_simulation


def test_second_order_low_rank_smoke():
    cfg = SimulationConfig(
        nx=8,
        nv=8,
        x_min=0.0,
        x_max=1.0,
        v_min=-6.0,
        v_max=6.0,
        dt=1e-5,
        t_max=1e-5,
        eps0_base=1e-2,
        rank=2,
        field_solver="upwind",
    )
    result = run_low_rank_simulation(cfg, initialize_second_order_equilibrium, verbose=False)
    assert result["f_history"].shape[-2:] == (8, 8)
    assert len(result["t_history"]) >= 2
    assert result["S_final"].shape == (2, 2)
    assert np.all(np.isfinite(np.asarray(result["f_final"])))
