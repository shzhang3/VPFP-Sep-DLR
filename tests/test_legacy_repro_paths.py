from __future__ import annotations

import numpy as np

from vpfp_dlr.config import SimulationConfig
from vpfp_dlr.numerics import create_grids, create_wave_numbers
from vpfp_dlr.problems import (
    initialize_legacy_first_order_ap,
    initialize_legacy_first_order_convergence,
    initialize_legacy_second_order_ap,
    initialize_legacy_second_order_convergence,
)
from vpfp_dlr.solvers.second_order import run_low_rank_simulation


def _grids(x_min=0.0, x_max=1.0):
    cfg = SimulationConfig(nx=8, nv=8, x_min=x_min, x_max=x_max, v_min=-6.0, v_max=6.0, dt=1e-5, t_max=1e-5, eps0_base=1e-3, rank=2)
    x_grid, dx, v_grid, dv = create_grids(cfg)
    k_vec = create_wave_numbers(cfg.nx, cfg.x_max - cfg.x_min)
    return cfg, x_grid, v_grid, k_vec


def test_legacy_first_order_initializers_are_constant_epsilon():
    _, x_grid, v_grid, k_vec = _grids()
    f_ap, e_ap, eps_ap, eta_ap = initialize_legacy_first_order_ap(x_grid, v_grid, k_vec, 1e-3)
    f_cv, e_cv, eps_cv, eta_cv = initialize_legacy_first_order_convergence(x_grid, v_grid, k_vec, 1e-3)
    assert f_ap.shape == (8, 8)
    assert f_cv.shape == (8, 8)
    assert np.allclose(np.asarray(eps_ap), 1e-3)
    assert np.allclose(np.asarray(eps_cv), 1e-3)
    assert not np.allclose(np.asarray(f_ap), np.asarray(f_cv))
    assert np.all(np.isfinite(np.asarray(eta_ap)))
    assert np.all(np.isfinite(np.asarray(e_ap)))


def test_second_order_legacy_ap_variant_smoke():
    cfg = SimulationConfig(
        nx=8,
        nv=8,
        x_min=0.0,
        x_max=1.0,
        v_min=-6.0,
        v_max=6.0,
        dt=1e-5,
        t_max=1e-5,
        eps0_base=1e-3,
        rank=2,
        field_solver="upwind",
    )
    result = run_low_rank_simulation(
        cfg,
        initialize_legacy_second_order_ap,
        s_step_variant="implicit_two_stage",
        final_field_source="recompute_from_state",
        verbose=False,
    )
    assert result["f_history"].shape[-2:] == (8, 8)
    assert np.all(np.isfinite(np.asarray(result["f_final"])))


def test_second_order_legacy_convergence_variant_smoke():
    cfg = SimulationConfig(
        nx=8,
        nv=8,
        x_min=0.0,
        x_max=1.0,
        v_min=-6.0,
        v_max=6.0,
        dt=1e-5,
        t_max=1e-5,
        eps0_base=1e-3,
        rank=2,
        field_solver="upwind",
    )
    result = run_low_rank_simulation(
        cfg,
        initialize_legacy_second_order_convergence,
        s_step_variant="explicit_predictor_corrector",
        final_field_source="use_predicted_next",
        verbose=False,
    )
    assert result["f_history"].shape[-2:] == (8, 8)
    assert np.all(np.isfinite(np.asarray(result["f_final"])))
