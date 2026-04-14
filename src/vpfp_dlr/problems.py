from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from .numerics import DTYPE, compute_gradient_periodic_fft, solve_poisson_periodic_fft


def constant_epsilon_profile(x_grid, eps0: float):
    return jnp.ones_like(x_grid, dtype=DTYPE) * eps0


def mixed_epsilon_profile(x_grid, eps0: float):
    bump = 0.5 * (jnp.tanh(5.0 - 10.0 * x_grid) + jnp.tanh(5.0 + 10.0 * x_grid))
    return jnp.where(x_grid <= 0.3, eps0 + bump, eps0).astype(DTYPE)


def _solve_field(rho0, eta, k_vec):
    phi0 = solve_poisson_periodic_fft(rho0 - eta, k_vec)
    return -compute_gradient_periodic_fft(phi0, k_vec)


def _maxwellian_with_shift(rho0, shift, v_grid):
    exponent = -0.5 * (v_grid[jnp.newaxis, :] - shift) ** 2
    return (rho0[:, jnp.newaxis] / jnp.sqrt(2.0 * jnp.pi)) * jnp.exp(exponent)


def initialize_first_order_non_equilibrium(x_grid, v_grid, k_vec, eps0_base: float):
    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    rho0 = jnp.sqrt(2.0 * jnp.pi) * (2.0 + jnp.cos(2.0 * jnp.pi * x_grid))
    eta = (2.0 * jnp.sqrt(2.0 * jnp.pi) / np.i0(1.0)) * jnp.exp(jnp.cos(2.0 * jnp.pi * x_grid))
    e0 = _solve_field(rho0, eta, k_vec)
    f0 = _maxwellian_with_shift(rho0, 1.5, v_grid)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_second_order_equilibrium(x_grid, v_grid, k_vec, eps0_base: float):
    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    rho0 = jnp.sqrt(2.0 * jnp.pi) * (2.0 + jnp.cos(2.0 * jnp.pi * x_grid))
    eta = (2.0 * jnp.sqrt(2.0 * jnp.pi) / np.i0(1.0)) * jnp.exp(jnp.cos(2.0 * jnp.pi * x_grid))
    e0 = _solve_field(rho0, eta, k_vec)
    f0 = _maxwellian_with_shift(rho0, e0[:, jnp.newaxis], v_grid)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_mixed_regime(x_grid, v_grid, k_vec, eps0_base: float):
    eps_vals = mixed_epsilon_profile(x_grid, eps0_base)
    rho0 = (jnp.sqrt(2.0 * jnp.pi) / 6.0) * (2.0 + jnp.sin(jnp.pi * x_grid))
    eta_base = jnp.exp(jnp.cos(jnp.pi * x_grid))
    c_eta = jnp.sum(rho0) / jnp.sum(eta_base)
    eta = c_eta * eta_base
    e0 = _solve_field(rho0, eta, k_vec)
    f0 = _maxwellian_with_shift(rho0, e0[:, jnp.newaxis], v_grid)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_bump_on_tail(x_grid, v_grid, k_vec, eps0_base: float, *, t_cold: float = 5.0e-3):
    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    rho0 = 0.3 + jnp.exp(-((x_grid - 0.3) ** 2) / 0.01)
    eta = 0.3 + jnp.exp(-((x_grid - 0.6) ** 2) / 0.01)
    e0 = _solve_field(rho0, eta, k_vec)
    f_main = jnp.exp(-v_grid[jnp.newaxis, :] ** 2 / 2.0)
    f_bump = jnp.exp(-((v_grid[jnp.newaxis, :] - 1.5) ** 2) / (2.0 * t_cold))
    f0 = (rho0[:, jnp.newaxis] / jnp.sqrt(2.0 * jnp.pi)) * (f_main + f_bump)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_cosine_bump_on_tail(
    x_grid,
    v_grid,
    k_vec,
    eps0_base: float,
    *,
    rho_mean: float = 1.0,
    rho_amplitude: float = 0.5,
    t_cold: float = 5.0e-3,
):
    """Two-beam velocity profile with a cosine density perturbation in space."""

    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    rho0 = rho_mean + rho_amplitude * jnp.cos(2.0 * jnp.pi * x_grid)
    eta = jnp.ones_like(x_grid, dtype=DTYPE) * rho_mean
    e0 = _solve_field(rho0, eta, k_vec)
    f_main = jnp.exp(-v_grid[jnp.newaxis, :] ** 2 / 2.0)
    f_bump = jnp.exp(-((v_grid[jnp.newaxis, :] - 1.5) ** 2) / (2.0 * t_cold))
    f0 = (rho0[:, jnp.newaxis] / jnp.sqrt(2.0 * jnp.pi)) * (f_main + f_bump)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_legacy_first_order_ap(x_grid, v_grid, k_vec, eps0_base: float):
    """Figure 1 first-order AP initializer."""

    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    eta = (1.6711 / 1.2661) * 0.5 * jnp.exp(jnp.cos(2.0 * jnp.pi * x_grid))
    rho0 = (jnp.sqrt(2.0 * jnp.pi) / 6.0) * (2.0 + jnp.sin(jnp.pi * x_grid))
    e0 = _solve_field(rho0, eta, k_vec)
    f0 = _maxwellian_with_shift(rho0, 1.5, v_grid)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_legacy_first_order_convergence(x_grid, v_grid, k_vec, eps0_base: float):
    """Figure 1 first-order convergence initializer."""

    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    eta = (1.6711 / 1.2661) * 0.5 * jnp.exp(jnp.cos(2.0 * jnp.pi * x_grid))
    rho0 = (jnp.sqrt(2.0 * jnp.pi) / 6.0) * (2.0 + jnp.sin(jnp.pi * x_grid))
    e0 = _solve_field(rho0, eta, k_vec)
    f0 = _maxwellian_with_shift(rho0, e0[:, jnp.newaxis], v_grid)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_legacy_second_order_ap(x_grid, v_grid, k_vec, eps0_base: float):
    """Figure 1 second-order AP initializer."""

    eps_vals = constant_epsilon_profile(x_grid, eps0_base)
    eta = (1.6711 / 1.2661) * 0.5 * jnp.exp(jnp.cos(jnp.pi * x_grid))
    rho0 = (jnp.sqrt(2.0 * jnp.pi) / 6.0) * (2.0 + jnp.sin(jnp.pi * x_grid))
    e0 = _solve_field(rho0, eta, k_vec)
    f0 = _maxwellian_with_shift(rho0, e0[:, jnp.newaxis], v_grid)
    return f0.astype(DTYPE), e0.astype(DTYPE), eps_vals.astype(DTYPE), eta.astype(DTYPE)


def initialize_legacy_second_order_convergence(x_grid, v_grid, k_vec, eps0_base: float):
    """Figure 1 second-order convergence initializer."""

    return initialize_legacy_second_order_ap(x_grid, v_grid, k_vec, eps0_base)


INITIALIZER_REGISTRY = {
    "first_order_non_equilibrium": initialize_first_order_non_equilibrium,
    "second_order_equilibrium": initialize_second_order_equilibrium,
    "mixed_regime": initialize_mixed_regime,
    "bump_on_tail": initialize_bump_on_tail,
    "gaussian_bump_on_tail_exact": initialize_bump_on_tail,
    "cosine_bump_on_tail": initialize_cosine_bump_on_tail,
    "figure1_first_order_ap": initialize_legacy_first_order_ap,
    "figure1_first_order_convergence": initialize_legacy_first_order_convergence,
    "figure1_second_order_ap": initialize_legacy_second_order_ap,
    "figure1_second_order_convergence": initialize_legacy_second_order_convergence,
    "legacy_first_order_ap": initialize_legacy_first_order_ap,
    "legacy_first_order_convergence": initialize_legacy_first_order_convergence,
    "legacy_second_order_ap": initialize_legacy_second_order_ap,
    "legacy_second_order_convergence": initialize_legacy_second_order_convergence,
}
