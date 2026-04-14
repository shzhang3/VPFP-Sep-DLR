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
    diffx_upwind_1st_order,
    diffx_upwind_2nd_order,
    initial_svd,
    solve_poisson_periodic_fft,
    weighted_qrd_spatial,
    weighted_qrd_velocity,
)

Initializer = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray, float], tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]


@partial(jax.jit, static_argnames=("diffx_fh", "qrdx_fh", "nv_static", "rank_static"))
def k_step_1st_order(xn, sn, vn, e_field, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, qrdx_fh, nv_static, rank_static):
    kn = xn @ sn
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = jnp.einsum("ki,k,kj->ij", vn, v_pos, vn) * dv
    c_vn = jnp.einsum("ki,k,kj->ij", vn, v_neg, vn) * dv
    d_plus_kn, d_minus_kn = diffx_fh(kn, dx)
    adv_rhs = -(d_plus_kn @ c_vp + d_minus_kn @ c_vn)
    k_explicit = kn + dt * adv_rhs

    beta = jnp.exp(-dv * e_field / 2.0)
    inv_beta = 1.0 / beta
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

    k_out = jax.vmap(solve_for_row)(k_explicit, beta, inv_beta, eps_vals)
    return qrdx_fh(k_out, dx)


@partial(jax.jit, static_argnames=("diffx_fh", "nv_static", "rank_static"))
def s_step_1st_order(s_in, x_in, v_in, e_field, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, nv_static, rank_static):
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = (v_in.T @ (v_pos[:, jnp.newaxis] * v_in)) * dv
    c_vn = (v_in.T @ (v_neg[:, jnp.newaxis] * v_in)) * dv
    d_plus_k, d_minus_k = diffx_fh(x_in @ s_in, dx)
    adv_rhs = (x_in.T @ (d_plus_k @ c_vp + d_minus_k @ c_vn)) * dx

    beta = jnp.exp(-dv * e_field / 2.0)
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]
    c_x_eps = (x_in.T @ (beta[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x_eps = (x_in.T @ (x_in / beta[:, jnp.newaxis] * eps_inv_col)) * dx
    inv_alpha_half = 1.0 / alpha_half
    m1 = jnp.einsum("k,km,kp->mp", alpha_half, v_in[:-1, :], v_in[1:, :])
    m3 = jnp.einsum("k,km,kp->mp", alpha_half, v_in[1:, :], v_in[1:, :])
    m2 = jnp.einsum("k,km,kp->mp", inv_alpha_half, v_in[:-1, :], v_in[:-1, :])
    m4 = jnp.einsum("k,km,kp->mp", inv_alpha_half, v_in[1:, :], v_in[:-1, :])
    m_a = (m1 - m3) / dv
    m_b = (m2 - m4) / dv
    fp_rhs = -(c_x_eps @ s_in @ m_a.T - d_x_eps @ s_in @ m_b.T)
    return s_in + dt * (adv_rhs + fp_rhs)


@partial(jax.jit, static_argnames=("diffx_fh", "qrdv_fh", "nv_static", "rank_static"))
def l_step_1st_order(s_in, x_in, v_in, e_field, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, qrdv_fh, nv_static, rank_static):
    l_in = v_in @ s_in.T
    k_in = x_in @ s_in
    d1_k, d2_k = diffx_fh(k_in, dx)
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    adv_term = -((d1_k @ (v_in * v_pos[:, jnp.newaxis]).T + d2_k @ (v_in * v_neg[:, jnp.newaxis]).T).T @ x_in) * dx
    l_explicit = l_in + dt * adv_term

    beta = jnp.exp(-dv * e_field / 2.0)
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]
    c_mat = (x_in.T @ (beta[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_mat = (x_in.T @ (x_in / beta[:, jnp.newaxis] * eps_inv_col)) * dx
    inv_alpha_half = 1.0 / alpha_half
    diag_a = jnp.concatenate([jnp.array([0.0], dtype=DTYPE), -alpha_half])
    m_a = jnp.diag(alpha_half, k=1) + jnp.diag(diag_a, k=0)
    diag_b = jnp.concatenate([-inv_alpha_half, jnp.array([0.0], dtype=DTYPE)])
    m_b = jnp.diag(inv_alpha_half, k=-1) + jnp.diag(diag_b, k=0)
    m_fp_l = (jnp.kron(c_mat, m_a) + jnp.kron(d_mat, m_b)) / dv**2
    system_matrix = jnp.eye(rank_static * nv_static, dtype=DTYPE) - dt * m_fp_l
    l_out_vector = jnp.linalg.solve(system_matrix, l_explicit.flatten(order="F"))
    l_out = l_out_vector.reshape((nv_static, rank_static), order="F")
    v_out, s_out_t = qrdv_fh(l_out, dv)
    return v_out, s_out_t.T


@partial(jax.jit, static_argnames=("diffx_fh", "nv_static", "rank_static"))
def s_step_imex2(s_in, x_in, v_in, e_n, e_stage1, e_stage2, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, nv_static, rank_static):
    dt_half = dt / 2.0
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = (v_in.T @ (v_pos[:, jnp.newaxis] * v_in)) * dv
    c_vn = (v_in.T @ (v_neg[:, jnp.newaxis] * v_in)) * dv
    inv_alpha_half = 1.0 / alpha_half
    m1k = jnp.einsum("k,km,kp->mp", alpha_half, v_in[:-1, :], v_in[1:, :])
    m3k = jnp.einsum("k,km,kp->mp", alpha_half, v_in[1:, :], v_in[1:, :])
    m2k = jnp.einsum("k,km,kp->mp", inv_alpha_half, v_in[:-1, :], v_in[:-1, :])
    m4k = jnp.einsum("k,km,kp->mp", inv_alpha_half, v_in[1:, :], v_in[:-1, :])
    m_a_vel = (m1k - m3k) / dv
    m_b_vel = (m2k - m4k) / dv
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]

    beta1 = jnp.exp(-dv * e_stage1 / 2.0)
    c_x1_eps = (x_in.T @ (beta1[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x1_eps = (x_in.T @ (x_in / beta1[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_s1 = -(jnp.kron(m_a_vel, c_x1_eps) - jnp.kron(m_b_vel, d_x1_eps))

    d_plus_k, d_minus_k = diffx_fh(x_in @ s_in, dx)
    adv_rhs_s_in = (x_in.T @ (d_plus_k @ c_vp + d_minus_k @ c_vn)) * dx
    rhs_s1_matrix = s_in + dt_half * adv_rhs_s_in
    system_matrix_s1 = jnp.eye(rank_static**2, dtype=DTYPE) - dt_half * m_fp_s1
    s_star = jnp.linalg.solve(system_matrix_s1, rhs_s1_matrix.flatten(order="F")).reshape((rank_static, rank_static), order="F")

    beta2 = jnp.exp(-dv * e_stage2 / 2.0)
    c_x2_eps = (x_in.T @ (beta2[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x2_eps = (x_in.T @ (x_in / beta2[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_s2 = -(jnp.kron(m_a_vel, c_x2_eps) - jnp.kron(m_b_vel, d_x2_eps))

    d_plus_k1, d_minus_k1 = diffx_fh(x_in @ s_star, dx)
    adv_rhs_s_star = (x_in.T @ (d_plus_k1 @ c_vp + d_minus_k1 @ c_vn)) * dx

    beta_n = jnp.exp(-dv * e_n / 2.0)
    c_xn_eps = (x_in.T @ (beta_n[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_xn_eps = (x_in.T @ (x_in / beta_n[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_sn = -(jnp.kron(m_a_vel, c_xn_eps) - jnp.kron(m_b_vel, d_xn_eps))
    fp_rhs_s_in = (m_fp_sn @ s_in.flatten(order="F")).reshape((rank_static, rank_static), order="F")

    rhs_s2_matrix = s_in + dt * adv_rhs_s_star + dt_half * fp_rhs_s_in
    system_matrix_s2 = jnp.eye(rank_static**2, dtype=DTYPE) - dt_half * m_fp_s2
    return jnp.linalg.solve(system_matrix_s2, rhs_s2_matrix.flatten(order="F")).reshape((rank_static, rank_static), order="F")


@partial(jax.jit, static_argnames=("diffx_fh", "nv_static", "rank_static"))
def s_step_imex2_explicit_pred(s_in, x_in, v_in, e_n, e_stage1, e_stage2, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, nv_static, rank_static):
    """Explicit-predictor / implicit-corrector S-step used by Figure 1 convergence."""

    dt_half = dt / 2.0
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = (v_in.T @ (v_pos[:, jnp.newaxis] * v_in)) * dv
    c_vn = (v_in.T @ (v_neg[:, jnp.newaxis] * v_in)) * dv
    inv_alpha_half = 1.0 / alpha_half
    m1k = jnp.einsum("k,km,kp->mp", alpha_half, v_in[:-1, :], v_in[1:, :])
    m3k = jnp.einsum("k,km,kp->mp", alpha_half, v_in[1:, :], v_in[1:, :])
    m2k = jnp.einsum("k,km,kp->mp", inv_alpha_half, v_in[:-1, :], v_in[:-1, :])
    m4k = jnp.einsum("k,km,kp->mp", inv_alpha_half, v_in[1:, :], v_in[:-1, :])
    m_a_vel = (m1k - m3k) / dv
    m_b_vel = (m2k - m4k) / dv
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]

    k_in = x_in @ s_in
    d_plus_k, d_minus_k = diffx_fh(k_in, dx)
    adv_rhs_s_in = (x_in.T @ (d_plus_k @ c_vp + d_minus_k @ c_vn)) * dx

    beta1 = jnp.exp(-dv * e_stage1 / 2.0)
    c_x1_eps = (x_in.T @ (beta1[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x1_eps = (x_in.T @ (x_in / beta1[:, jnp.newaxis] * eps_inv_col)) * dx
    fp_rhs_stage1 = -(c_x1_eps @ s_in @ m_a_vel.T - d_x1_eps @ s_in @ m_b_vel.T)
    s_star = s_in + dt_half * (adv_rhs_s_in + fp_rhs_stage1)

    k_star = x_in @ s_star
    d_plus_k1, d_minus_k1 = diffx_fh(k_star, dx)
    adv_rhs_s_star = (x_in.T @ (d_plus_k1 @ c_vp + d_minus_k1 @ c_vn)) * dx

    beta_n = jnp.exp(-dv * e_n / 2.0)
    c_xn_eps = (x_in.T @ (beta_n[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_xn_eps = (x_in.T @ (x_in / beta_n[:, jnp.newaxis] * eps_inv_col)) * dx
    fp_rhs_n = -(c_xn_eps @ s_in @ m_a_vel.T - d_xn_eps @ s_in @ m_b_vel.T)

    beta2 = jnp.exp(-dv * e_stage2 / 2.0)
    c_x2_eps = (x_in.T @ (beta2[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x2_eps = (x_in.T @ (x_in / beta2[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_s2 = -(jnp.kron(m_a_vel, c_x2_eps) - jnp.kron(m_b_vel, d_x2_eps))

    rhs_s2_matrix = s_in + dt * adv_rhs_s_star + dt_half * fp_rhs_n
    system_matrix_s2 = jnp.eye(rank_static**2, dtype=DTYPE) - dt_half * m_fp_s2
    return jnp.linalg.solve(system_matrix_s2, rhs_s2_matrix.flatten(order="F")).reshape((rank_static, rank_static), order="F")


@partial(jax.jit, static_argnames=("diffx_fh", "qrdx_fh", "nv_static", "rank_static"))
def k_step_imex2(xn, sn, vn, e_n, e_stage1, e_stage2, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, qrdx_fh, nv_static, rank_static):
    dt_half = dt / 2.0
    kn = xn @ sn
    v_pos, v_neg = jnp.maximum(v_grid, 0.0), jnp.minimum(v_grid, 0.0)
    c_vp = jnp.einsum("ki,k,kj->ij", vn, v_pos, vn) * dv
    c_vn = jnp.einsum("ki,k,kj->ij", vn, v_neg, vn) * dv
    inv_alpha_half = 1.0 / alpha_half
    a1 = jnp.einsum("k,km,kp->mp", alpha_half, vn[:-1, :], vn[1:, :])
    a2 = jnp.einsum("k,km,kp->mp", inv_alpha_half, vn[1:, :], vn[:-1, :])
    a3 = jnp.einsum("k,km,kp->mp", alpha_half, vn[1:, :], vn[1:, :])
    a4 = jnp.einsum("k,km,kp->mp", inv_alpha_half, vn[:-1, :], vn[:-1, :])
    a_coll = (a1 - a3) / dv
    b_coll = (a4 - a2) / dv

    beta1 = jnp.exp(-dv * e_stage1 / 2.0)
    inv_beta1 = 1.0 / beta1
    d_plus_kn, d_minus_kn = diffx_fh(kn, dx)
    adv_rhs_n = -(d_plus_kn @ c_vp + d_minus_kn @ c_vn)
    k_explicit_1 = kn + dt_half * adv_rhs_n

    def solve_stage1(k_row, beta_row, inv_beta_row, eps_row):
        matrix = jnp.eye(rank_static, dtype=DTYPE) - (dt_half / eps_row) * (beta_row * a_coll - inv_beta_row * b_coll)
        return jnp.linalg.solve(matrix, k_row)

    k1 = jax.vmap(solve_stage1)(k_explicit_1, beta1, inv_beta1, eps_vals)

    beta2 = jnp.exp(-dv * e_stage2 / 2.0)
    inv_beta2 = 1.0 / beta2
    beta_n = jnp.exp(-dv * e_n / 2.0)
    inv_beta_n = 1.0 / beta_n

    def fp_rhs_row(kn_row, beta_row, inv_beta_row, eps_row):
        fp_matrix = beta_row * a_coll - inv_beta_row * b_coll
        return (kn_row @ fp_matrix.T) / eps_row

    fp_rhs_n = jax.vmap(fp_rhs_row)(kn, beta_n, inv_beta_n, eps_vals)
    d_plus_k1, d_minus_k1 = diffx_fh(k1, dx)
    adv_rhs_1 = -(d_plus_k1 @ c_vp + d_minus_k1 @ c_vn)
    k_explicit_2 = kn + dt * adv_rhs_1 + dt_half * fp_rhs_n

    def solve_stage2(k_row, beta_row, inv_beta_row, eps_row):
        matrix = jnp.eye(rank_static, dtype=DTYPE) - (dt_half / eps_row) * (beta_row * a_coll - inv_beta_row * b_coll)
        return jnp.linalg.solve(matrix, k_row)

    k2 = jax.vmap(solve_stage2)(k_explicit_2, beta2, inv_beta2, eps_vals)
    return qrdx_fh(k2, dx)


@partial(jax.jit, static_argnames=("diffx_fh", "qrdv_fh", "nv_static", "rank_static"))
def l_step_imex2(s_in, x_in, v_in, e_n, e_stage1, e_stage2, dt, dx, dv, v_grid, alpha_half, eps_vals, diffx_fh, qrdv_fh, nv_static, rank_static):
    dt_half = dt / 2.0
    l_in = v_in @ s_in.T
    eps_inv_col = 1.0 / eps_vals[:, jnp.newaxis]
    inv_alpha_half = 1.0 / alpha_half
    superdiag_a = alpha_half
    maindiag_a = jnp.concatenate([jnp.array([0.0], dtype=DTYPE), -alpha_half])
    m_a_vel = jnp.diag(maindiag_a, k=0) + jnp.diag(superdiag_a, k=1)
    subdiag_b = inv_alpha_half
    maindiag_b = jnp.concatenate([-inv_alpha_half, jnp.array([0.0], dtype=DTYPE)])
    m_b_vel = jnp.diag(maindiag_b, k=0) + jnp.diag(subdiag_b, k=-1)

    beta_n = jnp.exp(-dv * e_n / 2.0)
    c_xn = (x_in.T @ (beta_n[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_xn = (x_in.T @ (x_in / beta_n[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_ln = (jnp.kron(c_xn, m_a_vel) + jnp.kron(d_xn, m_b_vel)) / dv**2

    beta1 = jnp.exp(-dv * e_stage1 / 2.0)
    c_x1 = (x_in.T @ (beta1[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x1 = (x_in.T @ (x_in / beta1[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_l1 = (jnp.kron(c_x1, m_a_vel) + jnp.kron(d_x1, m_b_vel)) / dv**2

    beta2 = jnp.exp(-dv * e_stage2 / 2.0)
    c_x2 = (x_in.T @ (beta2[:, jnp.newaxis] * x_in * eps_inv_col)) * dx
    d_x2 = (x_in.T @ (x_in / beta2[:, jnp.newaxis] * eps_inv_col)) * dx
    m_fp_l2 = (jnp.kron(c_x2, m_a_vel) + jnp.kron(d_x2, m_b_vel)) / dv**2

    v_pos_col = jnp.maximum(v_grid, 0.0)[:, jnp.newaxis]
    v_neg_col = jnp.minimum(v_grid, 0.0)[:, jnp.newaxis]

    def advection_rhs(s_local, x_local, v_local):
        k_local = x_local @ s_local
        d1_k, d2_k = diffx_fh(k_local, dx)
        return -((d1_k @ (v_local * v_pos_col).T + d2_k @ (v_local * v_neg_col).T).T @ x_local) * dx

    adv_rhs_l_in = advection_rhs(s_in, x_in, v_in)
    rhs_l1_matrix = l_in + dt_half * adv_rhs_l_in
    system_matrix_l1 = jnp.eye(rank_static * nv_static, dtype=DTYPE) - dt_half * m_fp_l1
    l_star = jnp.linalg.solve(system_matrix_l1, rhs_l1_matrix.flatten(order="F")).reshape((nv_static, rank_static), order="F")

    s_star_t = (v_in.T @ l_star) * dv
    adv_rhs_l_star = advection_rhs(s_star_t.T, x_in, v_in)
    fp_rhs_l_in = (m_fp_ln @ l_in.flatten(order="F")).reshape((nv_static, rank_static), order="F")
    rhs_l2_matrix = l_in + dt * adv_rhs_l_star + dt_half * fp_rhs_l_in
    system_matrix_l2 = jnp.eye(rank_static * nv_static, dtype=DTYPE) - dt_half * m_fp_l2
    l_out = jnp.linalg.solve(system_matrix_l2, rhs_l2_matrix.flatten(order="F")).reshape((nv_static, rank_static), order="F")

    v_out, s_out_t = qrdv_fh(l_out, dv)
    return v_out, s_out_t.T


@partial(jax.jit, static_argnames=("diffx_pred", "qrdx_fh", "qrdv_fh", "nv_static", "rank_static"))
def compute_stage_fields_once(xn, sn, vn, dt_full, dx, k_vec, v_grid, dv, eta_profile, eps_vals, alpha_half, diffx_pred, qrdx_fh, qrdv_fh, nv_static, rank_static):
    kn = xn @ sn
    rho_n = kn @ jnp.sum(vn, axis=0) * dv
    j_n = kn @ (vn.T @ v_grid) * dv
    d_jdx_n = compute_gradient_periodic_fft(j_n, k_vec)
    rho_stage1 = rho_n - (dt_full / 2.0) * d_jdx_n
    phi_s1 = solve_poisson_periodic_fft(rho_stage1 - eta_profile, k_vec)
    e_stage1 = -compute_gradient_periodic_fft(phi_s1, k_vec)

    dt_pred = dt_full / 2.0
    x_k, s_k = k_step_1st_order(xn, sn, vn, e_stage1, dt_pred, dx, dv, v_grid, alpha_half, eps_vals, diffx_pred, qrdx_fh, nv_static, rank_static)
    s_s = s_step_1st_order(s_k, x_k, vn, e_stage1, dt_pred, dx, dv, v_grid, alpha_half, eps_vals, diffx_pred, nv_static, rank_static)
    v_l, s_l = l_step_1st_order(s_s, x_k, vn, e_stage1, dt_pred, dx, dv, v_grid, alpha_half, eps_vals, diffx_pred, qrdv_fh, nv_static, rank_static)

    v_mom_star = (v_l.T @ v_grid) * dv
    j_star = x_k @ s_l @ v_mom_star
    d_jdx_star = compute_gradient_periodic_fft(j_star, k_vec)
    rho_stage2 = rho_n - dt_full * d_jdx_star
    phi_s2 = solve_poisson_periodic_fft(rho_stage2 - eta_profile, k_vec)
    e_stage2 = -compute_gradient_periodic_fft(phi_s2, k_vec)
    return e_stage1, e_stage2


def run_low_rank_simulation(
    config: SimulationConfig,
    initializer: Initializer,
    *,
    s_step_variant: str = "implicit_two_stage",
    final_field_source: str = "recompute_from_state",
    verbose: bool = False,
):
    if config.rank is None:
        raise ValueError("Second-order low-rank simulation requires config.rank")

    x_grid, dx, v_grid, dv = create_grids(config)
    k_vec = create_wave_numbers(config.nx, config.x_max - config.x_min)
    alpha_half = compute_alpha_half(v_grid, dv)
    f_init, e_n, eps_vals, eta_profile = initializer(x_grid, v_grid, k_vec, config.eps0_base)
    xn, sn, vn = initial_svd(f_init, config.rank, dx, dv)

    k_step = partial(k_step_imex2, diffx_fh=diffx_upwind_2nd_order, qrdx_fh=weighted_qrd_spatial, nv_static=config.nv, rank_static=config.rank)
    if s_step_variant == "implicit_two_stage":
        s_step_kernel = s_step_imex2
    elif s_step_variant == "explicit_predictor_corrector":
        s_step_kernel = s_step_imex2_explicit_pred
    else:
        raise ValueError(f"Unknown second-order s_step_variant: {s_step_variant}")
    s_step = partial(s_step_kernel, diffx_fh=diffx_upwind_2nd_order, nv_static=config.nv, rank_static=config.rank)
    l_step = partial(l_step_imex2, diffx_fh=diffx_upwind_2nd_order, qrdv_fh=weighted_qrd_velocity, nv_static=config.nv, rank_static=config.rank)
    field_updater = partial(
        compute_stage_fields_once,
        diffx_pred=diffx_upwind_1st_order,
        qrdx_fh=weighted_qrd_spatial,
        qrdv_fh=weighted_qrd_velocity,
        nv_static=config.nv,
        rank_static=config.rank,
    )

    f_history, e_history, t_history, mass_history = [], [], [], []
    for step_idx in range(config.num_steps + 1):
        if step_idx == 0 or step_idx % config.history_interval() == 0 or step_idx == config.num_steps:
            f_recon = (xn @ sn) @ vn.T
            f_history.append(f_recon)
            e_history.append(e_n)
            t_history.append(step_idx * config.dt)
            mass_history.append(jnp.sum(f_recon) * dx * dv)
            if verbose:
                print(f"[low-rank-2nd] step {step_idx}/{config.num_steps}")

        if step_idx == config.num_steps:
            break
        if jnp.isnan(xn).any() or jnp.isnan(sn).any() or jnp.isnan(vn).any() or jnp.isnan(e_n).any():
            raise FloatingPointError(f"NaN detected in second-order run at step {step_idx}")

        e_stage1, e_stage2 = field_updater(xn, sn, vn, config.dt, dx, k_vec, v_grid, dv, eta_profile, eps_vals, alpha_half)
        x_half, s1 = k_step(xn, sn, vn, e_n, e_stage1, e_stage2, config.dt / 2.0, dx, dv, v_grid, alpha_half, eps_vals)
        s2 = s_step(s1, x_half, vn, e_n, e_stage1, e_stage2, config.dt / 2.0, dx, dv, v_grid, alpha_half, eps_vals)
        v_half, s3 = l_step(s2, x_half, vn, e_n, e_stage1, e_stage2, config.dt, dx, dv, v_grid, alpha_half, eps_vals)
        s4 = s_step(s3, x_half, v_half, e_n, e_stage1, e_stage2, config.dt / 2.0, dx, dv, v_grid, alpha_half, eps_vals)
        xn, sn = k_step(x_half, s4, v_half, e_n, e_stage1, e_stage2, config.dt / 2.0, dx, dv, v_grid, alpha_half, eps_vals)
        vn = v_half

        if final_field_source == "recompute_from_state":
            kn_new = xn @ sn
            rho_np1 = kn_new @ jnp.sum(vn, axis=0) * dv
            phi_np1 = solve_poisson_periodic_fft(rho_np1 - eta_profile, k_vec)
            e_n = -compute_gradient_periodic_fft(phi_np1, k_vec)
        elif final_field_source == "use_predicted_next":
            e_n = e_stage2
        else:
            raise ValueError(f"Unknown second-order final_field_source: {final_field_source}")

    f_final = (xn @ sn) @ vn.T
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
