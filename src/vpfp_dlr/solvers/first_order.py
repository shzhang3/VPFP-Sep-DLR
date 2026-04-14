from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp

from ..config import SimulationConfig
from ..numerics import (
    DTYPE,
    compute_alpha_half,
    compute_gradient_periodic_fft,
    create_grids,
    create_wave_numbers,
    density_from_f,
    diffx_upwind_1st_order,
    initial_svd,
    solve_poisson_periodic_fft,
    weighted_qrd_spatial,
    weighted_qrd_velocity,
)

Initializer = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray, float], tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]


@jax.jit
def apply_transport_operator(f_n, dx, v_grid):
    v_pos = jnp.maximum(v_grid, 0.0)
    v_neg = jnp.minimum(v_grid, 0.0)
    dfdx_p, dfdx_m = diffx_upwind_1st_order(f_n, dx)
    return -(v_pos * dfdx_p + v_neg * dfdx_m)


@partial(jax.jit, static_argnames=["nv_static"])
def solve_collision_implicit(rhs, e_np1, eps_vals, alpha_half, dt, dv, nv_static):
    def solve_collision_for_one_column(f_col, e_col, eps_col):
        beta_col = jnp.exp(-dv * e_col / 2.0)
        inv_beta_col = 1.0 / beta_col
        bcoef = dt / (eps_col * dv**2)

        diag_a = jnp.zeros(nv_static)
        upper_a = jnp.zeros(nv_static - 1)
        lower_a = jnp.zeros(nv_static - 1)

        interior = jnp.arange(1, nv_static - 1)
        diag_a = diag_a.at[interior].set(-(inv_beta_col / alpha_half[interior] + beta_col * alpha_half[interior - 1]))
        upper_a = upper_a.at[interior].set(beta_col * alpha_half[interior])
        lower_a = lower_a.at[interior - 1].set(inv_beta_col / alpha_half[interior - 1])

        diag_a = diag_a.at[0].set(-inv_beta_col / alpha_half[0])
        diag_a = diag_a.at[nv_static - 1].set(-beta_col * alpha_half[nv_static - 2])
        upper_a = upper_a.at[0].set(beta_col * alpha_half[0])
        lower_a = lower_a.at[nv_static - 2].set(inv_beta_col / alpha_half[nv_static - 2])

        c_diag = 1.0 - bcoef * diag_a
        c_lower = -bcoef * lower_a
        c_upper = -bcoef * upper_a

        rhs_col = f_col.reshape(-1, 1)
        dl_padded = jnp.concatenate([jnp.array([0.0], dtype=DTYPE), c_lower])
        du_padded = jnp.concatenate([c_upper, jnp.array([0.0], dtype=DTYPE)])
        return jax.lax.linalg.tridiagonal_solve(dl_padded, c_diag, du_padded, rhs_col).flatten()

    return jax.vmap(solve_collision_for_one_column, in_axes=(0, 0, 0))(rhs, e_np1, eps_vals)


@partial(jax.jit, static_argnames=["nv_static"])
def full_vfp_step(f_n, e_np1, eps_vals, alpha_half, dt, dx, dv, v_grid, nv_static):
    adv_x = apply_transport_operator(f_n, dx, v_grid)
    f_adv = f_n + dt * adv_x
    return solve_collision_implicit(f_adv, e_np1, eps_vals, alpha_half, dt, dv, nv_static)


def density_increment_from_state(f_n, dt, dx, dv, v_grid, k_vec, field_solver: str):
    if field_solver == "spectral":
        j_n = jnp.sum(f_n * v_grid, axis=1) * dv
        return -dt * compute_gradient_periodic_fft(j_n, k_vec)
    if field_solver == "upwind":
        return dt * density_from_f(apply_transport_operator(f_n, dx, v_grid), dv)
    raise ValueError(f"Unknown field solver: {field_solver}")


@partial(jax.jit, static_argnames=("nv_static", "rank_static"))
def k_step(xn, sn, vn, e_np1, dt, dx, dv, v_grid, alpha_half, eps_vals, nv_static, rank_static):
    kn = xn @ sn
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = jnp.einsum("ki,k,kj->ij", vn, v_pos, vn) * dv
    c_vn = jnp.einsum("ki,k,kj->ij", vn, v_neg, vn) * dv
    d_plus_kn, d_minus_kn = diffx_upwind_1st_order(kn, dx)
    k_adv_rhs = -(d_plus_kn @ c_vp + d_minus_kn @ c_vn)
    k_explicit = kn + dt * k_adv_rhs

    beta_np1 = jnp.exp(-dv * e_np1 / 2.0)
    inv_beta_np1 = 1.0 / beta_np1
    inv_alpha_half = 1.0 / alpha_half
    a1 = jnp.einsum("k,km,kp->mp", alpha_half, vn[:-1, :], vn[1:, :])
    a3 = jnp.einsum("k,km,kp->mp", alpha_half, vn[1:, :], vn[1:, :])
    a4 = jnp.einsum("k,km,kp->mp", inv_alpha_half, vn[:-1, :], vn[:-1, :])
    a2 = jnp.einsum("k,km,kp->mp", inv_alpha_half, vn[1:, :], vn[:-1, :])
    a_coll = (a1 - a3) / dv
    b_coll = (a4 - a2) / dv

    def solve_for_row(k_row, beta_row, inv_beta_row, eps_row):
        matrix = jnp.eye(rank_static, dtype=DTYPE) - (dt / eps_row) * (beta_row * a_coll - inv_beta_row * b_coll)
        return jnp.linalg.solve(matrix, k_row)

    k_np1 = jax.vmap(solve_for_row)(k_explicit, beta_np1, inv_beta_np1, eps_vals)
    return weighted_qrd_spatial(k_np1, dx)


@partial(jax.jit, static_argnames=("nv_static", "rank_static"))
def s_step(s_in, x_np1, vn, e_np1, dt, dx, dv, v_grid, alpha_half, eps_vals, nv_static, rank_static):
    k_adv_source = x_np1 @ s_in
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = (vn.T @ (v_pos[:, jnp.newaxis] * vn)) * dv
    c_vn = (vn.T @ (v_neg[:, jnp.newaxis] * vn)) * dv
    d_plus_k, d_minus_k = diffx_upwind_1st_order(k_adv_source, dx)
    adv_rhs = (x_np1.T @ (d_plus_k @ c_vp + d_minus_k @ c_vn)) * dx

    beta_np1 = jnp.exp(-dv * e_np1 / 2.0)
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]
    c_x_eps = (x_np1.T @ (beta_np1[:, jnp.newaxis] * x_np1 * eps_inv_col)) * dx
    d_x_eps = (x_np1.T @ (x_np1 / beta_np1[:, jnp.newaxis] * eps_inv_col)) * dx

    inv_alpha_half = 1.0 / alpha_half
    m1 = jnp.einsum("k,km,kp->mp", alpha_half, vn[:-1, :], vn[1:, :])
    m3 = jnp.einsum("k,km,kp->mp", alpha_half, vn[1:, :], vn[1:, :])
    m2 = jnp.einsum("k,km,kp->mp", inv_alpha_half, vn[:-1, :], vn[:-1, :])
    m4 = jnp.einsum("k,km,kp->mp", inv_alpha_half, vn[1:, :], vn[:-1, :])
    m_a = (m1 - m3) / dv
    m_b = (m2 - m4) / dv

    fp_rhs = -(c_x_eps @ s_in @ m_a.T - d_x_eps @ s_in @ m_b.T)
    return s_in + dt * (adv_rhs + fp_rhs)


@partial(jax.jit, static_argnames=("nv_static", "rank_static"))
def l_step(x_np1, s_hat2, vn, e_np1, dt, dx, dv, v_grid, alpha_half, eps_vals, nv_static, rank_static):
    l_in = vn @ s_hat2.T
    kn_l = x_np1 @ s_hat2
    d_plus_k, d_minus_k = diffx_upwind_1st_order(kn_l, dx)
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    adv_term = -((d_plus_k @ (vn * v_pos[:, jnp.newaxis]).T + d_minus_k @ (vn * v_neg[:, jnp.newaxis]).T).T @ x_np1) * dx
    l_explicit = l_in + dt * adv_term

    beta_np1 = jnp.exp(-dv * e_np1 / 2.0)
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]
    c_mat = (x_np1.T @ (beta_np1[:, jnp.newaxis] * x_np1 * eps_inv_col)) * dx
    d_mat = (x_np1.T @ (x_np1 / beta_np1[:, jnp.newaxis] * eps_inv_col)) * dx

    inv_alpha_half = 1.0 / alpha_half
    diag_a = jnp.concatenate([jnp.array([0.0], dtype=DTYPE), -alpha_half])
    m_a = jnp.diag(alpha_half, k=1) + jnp.diag(diag_a, k=0)
    diag_b = jnp.concatenate([-inv_alpha_half, jnp.array([0.0], dtype=DTYPE)])
    m_b = jnp.diag(inv_alpha_half, k=-1) + jnp.diag(diag_b, k=0)

    m_fp_l = (jnp.kron(c_mat, m_a) + jnp.kron(d_mat, m_b)) / dv**2
    system_matrix = jnp.eye(rank_static * nv_static, dtype=DTYPE) - dt * m_fp_l
    l_np1_vector = jnp.linalg.solve(system_matrix, l_explicit.flatten(order="F"))
    l_np1 = l_np1_vector.reshape((nv_static, rank_static), order="F")
    v_np1, s_np1_t = weighted_qrd_velocity(l_np1, dv)
    return v_np1, s_np1_t.T


def _predict_density_full(f_n, dt, dx, dv, v_grid, k_vec, field_solver: str):
    rho_n = density_from_f(f_n, dv)
    return rho_n + density_increment_from_state(f_n, dt, dx, dv, v_grid, k_vec, field_solver)


def _predict_density_low_rank(xn, sn, vn, dt, dx, dv, v_grid, k_vec, field_solver: str):
    kn = xn @ sn
    rho_n = kn @ jnp.sum(vn, axis=0) * dv
    if field_solver == "spectral":
        j_n = kn @ (vn.T @ v_grid) * dv
        d_jdx = compute_gradient_periodic_fft(j_n, k_vec)
        return rho_n - dt * d_jdx
    if field_solver == "upwind":
        v_pos = jnp.maximum(v_grid, 0.0)
        v_neg = jnp.minimum(v_grid, 0.0)
        mom_v_plus = jnp.sum(vn * v_pos[:, None], axis=0) * dv
        mom_v_minus = jnp.sum(vn * v_neg[:, None], axis=0) * dv
        j_plus = kn @ mom_v_plus
        j_minus = kn @ mom_v_minus
        div_j_plus, _ = diffx_upwind_1st_order(j_plus, dx)
        _, div_j_minus = diffx_upwind_1st_order(j_minus, dx)
        return rho_n - dt * (div_j_plus + div_j_minus)
    raise ValueError(f"Unknown field solver: {field_solver}")


def run_full_tensor_simulation(config: SimulationConfig, initializer: Initializer, *, verbose: bool = False):
    x_grid, dx, v_grid, dv = create_grids(config)
    k_vec = create_wave_numbers(config.nx, config.x_max - config.x_min)
    alpha_half = compute_alpha_half(v_grid, dv)
    f_n, e_n, eps_vals, eta_profile = initializer(x_grid, v_grid, k_vec, config.eps0_base)

    f_history, e_history, t_history, mass_history = [], [], [], []
    for step_idx in range(config.num_steps + 1):
        if step_idx == 0 or step_idx % config.history_interval() == 0 or step_idx == config.num_steps:
            f_history.append(f_n)
            e_history.append(e_n)
            t_history.append(step_idx * config.dt)
            mass_history.append(jnp.sum(f_n) * dx * dv)
            if verbose:
                print(f"[full] step {step_idx}/{config.num_steps}")

        if step_idx == config.num_steps:
            break
        if jnp.isnan(f_n).any() or jnp.isnan(e_n).any():
            raise FloatingPointError(f"NaN detected in full-tensor run at step {step_idx}")

        rho_np1 = _predict_density_full(f_n, config.dt, dx, dv, v_grid, k_vec, config.field_solver)
        phi_np1 = solve_poisson_periodic_fft(rho_np1 - eta_profile, k_vec)
        e_np1 = -compute_gradient_periodic_fft(phi_np1, k_vec)
        f_n = full_vfp_step(f_n, e_np1, eps_vals, alpha_half, config.dt, dx, dv, v_grid, config.nv)
        e_n = e_np1

    return {
        "f_history": jnp.stack(f_history),
        "E_history": jnp.stack(e_history),
        "t_history": jnp.array(t_history, dtype=DTYPE),
        "mass_history": jnp.array(mass_history, dtype=DTYPE),
        "x_grid": x_grid,
        "v_grid": v_grid,
        "dx": dx,
        "dv": dv,
        "eps_vals": eps_vals,
        "eta_profile": eta_profile,
        "f_final": f_n,
        "E_final": e_n,
    }


def run_low_rank_simulation(config: SimulationConfig, initializer: Initializer, *, verbose: bool = False):
    if config.rank is None:
        raise ValueError("First-order low-rank simulation requires config.rank")

    x_grid, dx, v_grid, dv = create_grids(config)
    k_vec = create_wave_numbers(config.nx, config.x_max - config.x_min)
    alpha_half = compute_alpha_half(v_grid, dv)
    f_initial, e_n, eps_vals, eta_profile = initializer(x_grid, v_grid, k_vec, config.eps0_base)
    xn, sn, vn = initial_svd(f_initial, config.rank, dx, dv)

    f_history, e_history, t_history, mass_history = [], [], [], []
    for step_idx in range(config.num_steps + 1):
        if step_idx == 0 or step_idx % config.history_interval() == 0 or step_idx == config.num_steps:
            f_recon = xn @ sn @ vn.T
            f_history.append(f_recon)
            e_history.append(e_n)
            t_history.append(step_idx * config.dt)
            mass_history.append(jnp.sum(f_recon) * dx * dv)
            if verbose:
                print(f"[low-rank-1st] step {step_idx}/{config.num_steps}")

        if step_idx == config.num_steps:
            break
        if jnp.isnan(sn).any() or jnp.isnan(xn).any() or jnp.isnan(vn).any():
            raise FloatingPointError(f"NaN detected in low-rank run at step {step_idx}")

        rho_np1 = _predict_density_low_rank(xn, sn, vn, config.dt, dx, dv, v_grid, k_vec, config.field_solver)
        phi_np1 = solve_poisson_periodic_fft(rho_np1 - eta_profile, k_vec)
        e_np1 = -compute_gradient_periodic_fft(phi_np1, k_vec)

        x_np1, s_hat1 = k_step(xn, sn, vn, e_np1, config.dt, dx, dv, v_grid, alpha_half, eps_vals, config.nv, config.rank)
        s_hat2 = s_step(s_hat1, x_np1, vn, e_np1, config.dt, dx, dv, v_grid, alpha_half, eps_vals, config.nv, config.rank)
        v_np1, s_np1 = l_step(x_np1, s_hat2, vn, e_np1, config.dt, dx, dv, v_grid, alpha_half, eps_vals, config.nv, config.rank)
        xn, sn, vn, e_n = x_np1, s_np1, v_np1, e_np1

    f_final = xn @ sn @ vn.T
    return {
        "f_history": jnp.stack(f_history),
        "E_history": jnp.stack(e_history),
        "t_history": jnp.array(t_history, dtype=DTYPE),
        "mass_history": jnp.array(mass_history, dtype=DTYPE),
        "x_grid": x_grid,
        "v_grid": v_grid,
        "dx": dx,
        "dv": dv,
        "eps_vals": eps_vals,
        "eta_profile": eta_profile,
        "f_final": f_final,
        "E_final": e_n,
        "X_final": xn,
        "S_final": sn,
        "V_final": vn,
    }
