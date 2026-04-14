from __future__ import annotations

import numpy as np

from vpfp_dlr.config import SimulationConfig
from vpfp_dlr.numerics import create_grids, create_wave_numbers
from vpfp_dlr.problems import (
    initialize_bump_on_tail,
    initialize_cosine_bump_on_tail,
    initialize_first_order_non_equilibrium,
    initialize_mixed_regime,
    initialize_second_order_equilibrium,
    mixed_epsilon_profile,
)


def _grids(x_min=0.0, x_max=1.0):
    cfg = SimulationConfig(nx=8, nv=8, x_min=x_min, x_max=x_max, v_min=-6.0, v_max=6.0, dt=1e-3, t_max=1e-3, eps0_base=1e-3, rank=2)
    x_grid, dx, v_grid, dv = create_grids(cfg)
    k_vec = create_wave_numbers(cfg.nx, cfg.x_max - cfg.x_min)
    return cfg, x_grid, v_grid, k_vec


def test_first_order_initializer_shapes():
    _, x_grid, v_grid, k_vec = _grids()
    f0, e0, eps_vals, eta = initialize_first_order_non_equilibrium(x_grid, v_grid, k_vec, 1e-3)
    assert f0.shape == (8, 8)
    assert e0.shape == (8,)
    assert eps_vals.shape == (8,)
    assert eta.shape == (8,)


def test_second_order_initializer_shapes():
    _, x_grid, v_grid, k_vec = _grids()
    f0, e0, eps_vals, eta = initialize_second_order_equilibrium(x_grid, v_grid, k_vec, 1e-3)
    assert f0.shape == (8, 8)
    assert np.all(np.isfinite(np.asarray(f0)))
    assert np.all(np.isfinite(np.asarray(e0)))


def test_mixed_regime_epsilon_profile_varies():
    cfg, x_grid, v_grid, k_vec = _grids(x_min=-1.0, x_max=1.0)
    f0, e0, eps_vals, eta = initialize_mixed_regime(x_grid, v_grid, k_vec, 1e-3)
    assert f0.shape == (8, 8)
    assert float(np.max(np.asarray(eps_vals))) > float(np.min(np.asarray(eps_vals)))
    direct = mixed_epsilon_profile(x_grid, cfg.eps0_base)
    assert np.allclose(np.asarray(eps_vals), np.asarray(direct))


def test_bump_on_tail_initializer_shapes():
    _, x_grid, v_grid, k_vec = _grids()
    f0, e0, eps_vals, eta = initialize_bump_on_tail(x_grid, v_grid, k_vec, 1e-3)
    assert f0.shape == (8, 8)
    assert e0.shape == (8,)


def test_cosine_bump_on_tail_initializer_shapes():
    _, x_grid, v_grid, k_vec = _grids()
    f0, e0, eps_vals, eta = initialize_cosine_bump_on_tail(x_grid, v_grid, k_vec, 1e-3)
    assert f0.shape == (8, 8)
    assert e0.shape == (8,)
    assert eps_vals.shape == (8,)
    assert eta.shape == (8,)
    assert np.all(np.asarray(f0) > 0.0)
