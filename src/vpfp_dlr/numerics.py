from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .config import SimulationConfig

jax.config.update("jax_enable_x64", True)
DTYPE = jnp.float64


def create_grids(config: "SimulationConfig"):
    dx = (config.x_max - config.x_min) / config.nx
    x_grid = jnp.linspace(config.x_min + dx / 2.0, config.x_max - dx / 2.0, config.nx, dtype=DTYPE)
    dv = (config.v_max - config.v_min) / config.nv
    v_grid = jnp.linspace(config.v_min + dv / 2.0, config.v_max - dv / 2.0, config.nv, dtype=DTYPE)
    return x_grid, dx, v_grid, dv


def create_wave_numbers(nx: int, length_x: float):
    return 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=length_x / nx)


def solve_poisson_periodic_fft(rhs, k_vec):
    rhs_fft = jnp.fft.fft(rhs)
    phi_fft = jnp.zeros_like(rhs_fft)
    k_sq = k_vec**2
    inv_k_sq = jnp.where(k_sq != 0, 1.0 / k_sq, 0.0)
    phi_fft = rhs_fft * inv_k_sq
    phi_fft = phi_fft.at[0].set(0.0)
    return jnp.fft.ifft(phi_fft).real


def compute_gradient_periodic_fft(phi, k_vec):
    phi_fft = jnp.fft.fft(phi)
    grad_phi_fft = 1j * k_vec * phi_fft
    return jnp.fft.ifft(grad_phi_fft).real


def diffx_upwind_1st_order(f, dx):
    f_p1 = jnp.roll(f, -1, axis=0)
    f_m1 = jnp.roll(f, 1, axis=0)
    d_plus = (f - f_m1) / dx
    d_minus = (f_p1 - f) / dx
    return d_plus, d_minus


@jax.jit
def diffx_upwind_2nd_order(f, dx):
    f_p1 = jnp.roll(f, -1, axis=0)
    f_p2 = jnp.roll(f, -2, axis=0)
    f_m1 = jnp.roll(f, 1, axis=0)
    f_m2 = jnp.roll(f, 2, axis=0)
    d_plus = (3.0 * f - 4.0 * f_m1 + f_m2) / (2.0 * dx)
    d_minus = (-3.0 * f + 4.0 * f_p1 - f_p2) / (2.0 * dx)
    return d_plus, d_minus


def compute_alpha_half(v_grid, dv):
    v_half = v_grid[:-1] + dv / 2.0
    return jnp.exp(dv * v_half / 2.0).astype(DTYPE)


@jax.jit
def weighted_qrd_spatial(K, dx):
    q_mat, r_mat = jax.scipy.linalg.qr(K, mode="economic")
    return q_mat / jnp.sqrt(dx), r_mat * jnp.sqrt(dx)


@jax.jit
def weighted_qrd_velocity(L, dv):
    q_mat, r_mat = jax.scipy.linalg.qr(L, mode="economic")
    return q_mat / jnp.sqrt(dv), r_mat * jnp.sqrt(dv)


def initial_svd(f_initial, rank: int, dx: float, dv: float):
    u_mat, s_vals, vh_mat = jnp.linalg.svd(f_initial, full_matrices=False)
    x0 = u_mat[:, :rank] / jnp.sqrt(dx)
    v0 = vh_mat.T[:, :rank] / jnp.sqrt(dv)
    s0 = jnp.diag(s_vals[:rank]) * jnp.sqrt(dx * dv)
    return x0.astype(DTYPE), s0.astype(DTYPE), v0.astype(DTYPE)


def density_from_f(f, dv):
    return jnp.sum(f, axis=1) * dv


def velocity_marginal_from_f(f, dx):
    return jnp.sum(f, axis=0) * dx


def make_maxwellian(rho_x, e_x, v_grid):
    vx = v_grid[jnp.newaxis, :]
    ex = e_x[:, jnp.newaxis]
    return (rho_x[:, jnp.newaxis] / jnp.sqrt(2.0 * jnp.pi)) * jnp.exp(-0.5 * (vx - ex) ** 2)


def l1_phase(fa, fb, dx, dv):
    return jnp.sum(jnp.abs(fa - fb)) * dx * dv


def l1_x(fa, fb, dx, dv):
    rho_a = density_from_f(fa, dv)
    rho_b = density_from_f(fb, dv)
    return jnp.sum(jnp.abs(rho_a - rho_b)) * dx


def l1_v(fa, fb, dx, dv):
    m_a = velocity_marginal_from_f(fa, dx)
    m_b = velocity_marginal_from_f(fb, dx)
    return jnp.sum(jnp.abs(m_a - m_b)) * dv


def pointwise_ap_error(f, e_x, v_grid, dv):
    rho_x = density_from_f(f, dv)
    m_eq = make_maxwellian(rho_x, e_x, v_grid)
    return jnp.sum(jnp.abs(f - m_eq), axis=1) * dv


def to_numpy(arr):
    return np.asarray(arr)
