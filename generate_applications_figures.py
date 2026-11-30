#!/usr/bin/env python3
"""
generate_applications_figures.py
================================
Generates 4 publication-grade vector PDF figures (plus PNG previews for visual QA)
in figures/ for clocks_applications.tex, directly from the computed datasets in data_clocks/.
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expi, digamma, loggamma

from faddeeva_zero_detector import (
    compute_spectrum_fft, faddeeva_K, fit_joint_zeros, find_peaks_1d,
    SIG_LIST, SIG_SAFE, U_BINS,
)
from hooley_and_races_lab import ARTIN_A, ZETA_ZEROS, explicit_osc, compute_dirichlet_zeros_from_primes
from katz_sarnak_and_frontier_lab import weil_baseline, rvm_count_artin

# Publication typography
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1f5a99"
C_RED = "#c0392b"
C_TEAL = "#16806c"
C_AMBER = "#d37a0f"
C_PURPLE = "#6c4b9e"
C_GRAY = "#555555"


def save_fig(fig, stem):
    os.makedirs("figures", exist_ok=True)
    pdf_path = f"figures/{stem}.pdf"
    png_path = f"data_clocks/{stem}_preview.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} (preview: {png_path})")


def make_fig1():
    """Fig 1: Settling L_5 & L_7 without sigma < 0.5 + L_7 doublet super-resolution."""
    with open("data_clocks/faddeeva_results.json") as f:
        fd = json.load(f)

    sig_1e8 = np.fromfile("data_clocks/sig_1e8.bin", dtype=np.float64).reshape(4, 5, U_BINS)
    U_fit = 7.5
    spec7 = {}
    tg = None
    for si, s in enumerate(SIG_LIST):
        tg, F = compute_spectrum_fft(sig_1e8[3, si], U=U_fit, u_cut=18.42)
        spec7[s] = F

    # Reconstruct L_7 2-zero vs 1-zero models on [4.0, 5.7]
    t_hi, F7_hi = compute_spectrum_fft(sig_1e8[3, 2], U=11.0, u_cut=18.42)
    pks7_raw, _ = find_peaks_1d(t_hi, F7_hi.real, 0.8, 10.5, rel_thresh=0.04)
    pks7_1 = [float(g) for g in pks7_raw]
    pks7_2 = []
    for g in pks7_raw:
        if abs(g - 5.32) < 0.12:
            pks7_2.extend([float(g - 0.08), float(g + 0.08)])
        else:
            pks7_2.append(float(g))
    fixed7_1 = {j for j, g in enumerate(pks7_1) if g > 5.7}
    fixed7_2 = {j for j, g in enumerate(pks7_2) if g > 5.7}
    res7_1 = fit_joint_zeros(tg, spec7, SIG_SAFE, pks7_1, U=U_fit, t_lo=0.8, t_hi=5.65,
                             bg_deg=2, gamma_tol=0.22, fixed_beta_indices=fixed7_1, include_conjugates=True)
    res7_2 = fit_joint_zeros(tg, spec7, SIG_SAFE, pks7_2, U=U_fit, t_lo=0.8, t_hi=5.65,
                             bg_deg=2, gamma_tol=0.22, fixed_beta_indices=fixed7_2, include_conjugates=True)

    # Build fitted curve at sigma = 0.5 on [0.8, 5.65]
    mask = (tg >= 0.8) & (tg <= 5.65)
    tw = tg[mask]
    tc = (tw - 0.5 * (0.8 + 5.65)) / (0.5 * (5.65 - 0.8))
    V = np.vstack([tc ** k for k in range(3)]).T
    Q, _ = np.linalg.qr(V)

    def eval_curve(res, s):
        betas, gams = res["betas"], res["gammas"]
        zp = (betas[:, None] - s) + 1j * (gams[:, None] - tw[None, :])
        zm = (betas[:, None] - s) + 1j * (-gams[:, None] - tw[None, :])
        M = np.sum(faddeeva_K(zp, U_fit), axis=0) + np.sum(faddeeva_K(zm, U_fit), axis=0)
        F_s = spec7[s][mask]
        bg = Q @ (Q.T @ (F_s - M))
        return F_s, M + bg

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A: Settled betas for L_5 (12 zeros), L_7 (10 zeros), and planted controls
    g5 = np.array(fd["L5_settled"]["gammas"])
    b5 = np.array(fd["L5_settled"]["betas_1e8_safe"])
    b5_all = np.array(fd["L5_settled"]["betas_1e8_all5"])
    g7 = np.array(fd["L7_settled"]["gammas"])
    b7 = np.array(fd["L7_settled"]["betas_1e8_safe"])
    b7_all = np.array(fd["L7_settled"]["betas_1e8_all5"])

    ax1.axhline(0.5, color="black", lw=1.0, ls="--", zorder=1)
    ax1.axhspan(0.48, 0.52, color="#dceaf7", alpha=0.55, zorder=0, label=r"$|\beta - 0.5| \leq 0.02$")

    ax1.plot(g5, b5, "o-", color=C_BLUE, ms=5.0, lw=1.1, label=r"$L_5$ joint ($\sigma \in \{0.5,0.6,0.7\}$)")
    ax1.plot(g5, b5_all, "s", color=C_BLUE, mfc="white", ms=4.2, mew=1.0, alpha=0.85, label=r"$L_5$ joint ($\sigma \in [0.3,0.7]$)")
    ax1.plot(g7, b7, "^-", color=C_TEAL, ms=5.4, lw=1.1, label=r"$L_7$ joint ($\sigma \in \{0.5,0.6,0.7\}$)")

    # Planted off-line controls inside crowded L_5
    for idx_c, ctrl in enumerate(fd["L5_planted_controls_safe"]):
        lbl_t = r"Planted $\beta_0$ inside $L_5$" if idx_c == 0 else None
        lbl_f = r"Recovered $\hat{\beta}$ ($\sigma \geq 0.5$)" if idx_c == 0 else None
        ax1.scatter([ctrl["gamma_true"]], [ctrl["beta_true"]], marker="x", s=52, color=C_RED, lw=1.5, zorder=5, label=lbl_t)
        ax1.scatter([ctrl["gamma_fit"]], [ctrl["beta_fit"]], marker="D", s=26, facecolors="none", edgecolors=C_RED, lw=1.2, zorder=6, label=lbl_f)

    # Annotate old single-zero spread
    ax1.annotate("Single-zero fit\nspread ($0.18$–$0.50$)", xy=(1.9, 0.435), xytext=(2.4, 0.422),
                 fontsize=7.8, color=C_GRAY, style="italic",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#bbbbbb", lw=0.6))
    ax1.set_xlim(0.8, 9.3)
    ax1.set_ylim(0.415, 0.625)
    ax1.set_xlabel(r"Zero height $\gamma$")
    ax1.set_ylabel(r"Fitted real part $\hat{\beta}$")
    ax1.set_title(r"(a) Joint multi-zero $\hat{\beta}$ for $L_5, L_7$ ($\sigma \geq 0.5$ only) & planted controls")
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1, fontsize=7.3)

    # Panel B: L_7 doublet super-resolution near gamma ~ 5.3 across sigma = 0.5, 0.6, 0.7
    zoom = (tw >= 3.65) & (tw <= 5.62)
    twz = tw[zoom]
    colors_s = {0.5: C_BLUE, 0.6: C_TEAL, 0.7: C_AMBER}
    for s in SIG_SAFE:
        F_s, M2 = eval_curve(res7_2, s)
        _, M1 = eval_curve(res7_1, s)
        ax2.plot(twz, F_s[zoom].real, color=colors_s[s], lw=2.0, alpha=0.45,
                 label=rf"Clock data ($\sigma={s}$)")
        ax2.plot(twz, M2[zoom].real, color=colors_s[s], lw=1.1, ls="-")
        if s == 0.5:
            ax2.plot(twz, M1[zoom].real, color=C_RED, lw=1.1, ls=":", label=r"1-zero fit at $5.32$ (RMS $0.0146$)")

    # Mark the resolved doublet components
    ax2.axvline(5.1615, color=C_PURPLE, lw=0.9, ls="--", alpha=0.85)
    ax2.axvline(5.3789, color=C_PURPLE, lw=0.9, ls="--", alpha=0.85)
    ax2.annotate(r"Resolved doublet" + "\n" + r"$\gamma = 5.162,\; 5.379$" + "\n" + r"(RMS $-38.6\%$)",
                 xy=(5.16, 2.35), xytext=(3.82, 1.65),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9),
                 fontsize=7.8, color=C_PURPLE,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f8f5fc", ec=C_PURPLE, lw=0.6))
    ax2.set_xlim(3.65, 5.62)
    ax2.set_ylim(-3.1, 3.05)
    ax2.set_xlabel(r"Frequency $t$")
    ax2.set_ylabel(r"$\mathrm{Re}\,F_\sigma(t)$ ($L_7$, $X = 10^8$, $U = 7.5$)")
    ax2.set_title(r"(b) $L_7$ multi-$\sigma$ joint fit & super-resolution of $\gamma \approx 5.3$ doublet")
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "apps_fig1_l5_l7_settled")


def make_fig2():
    """Fig 2: Hooley primitive-root reconstruction + Chebotarev 3-way prime races."""
    with open("data_clocks/hooley_races_results.json") as f:
        hr = json.load(f)

    cum_pi = np.fromfile("data_clocks/cum_pi.bin", dtype=np.uint64).astype(np.float64)
    cum_pr = np.fromfile("data_clocks/cum_primroot.bin", dtype=np.uint64).astype(np.float64)
    cum_race = np.fromfile("data_clocks/cum_race.bin", dtype=np.uint64).reshape(3, 3, 4000).astype(np.float64)
    s05_1e8 = np.fromfile("data_clocks/s05_1e8.bin", dtype=np.float64).reshape(9, U_BINS)

    u_min, u_max, n_bins = 4.0, math.log(1e8), 4000
    du_c = (u_max - u_min) / n_bins
    u = u_min + (np.arange(n_bins) + 1.0) * du_c
    x = np.exp(u)
    Li_x = expi(np.log(x)) - expi(math.log(2.0))
    Li_sqrt = expi(0.5 * np.log(x)) - expi(math.log(2.0))
    pi_tot = cum_pi + 1.0
    scale_x = u / np.sqrt(x)

    E_li = scale_x * (cum_pr - ARTIN_A * Li_x)

    # Reconstruct Hooley curve using clock-extracted zeros
    def get_z(g, U, tm, rt=0.05):
        t, F = compute_spectrum_fft(g, U=U, u_cut=18.42)
        pks, _ = find_peaks_1d(t, F.real, 0.8, tm, rel_thresh=rt)
        return pks

    z_L2 = get_z(s05_1e8[0], 8.5, 60.0, 0.06)
    z_L3 = get_z(s05_1e8[1], 9.0, 45.0, 0.05)
    z_L6 = get_z(s05_1e8[4] - s05_1e8[1] - s05_1e8[0], 9.5, 30.0, 0.05)
    z_L5 = get_z(s05_1e8[3], 10.5, 25.0, 0.04)
    chi_m3 = lambda p: 0 if p == 3 else (1 if p % 3 == 1 else -1)
    chi_2 = lambda p: 0 if p == 2 else (1 if (p % 8 in (1, 7)) else -1)
    z_c3 = compute_dirichlet_zeros_from_primes(3, chi_m3, tmax=45.0)
    z_c24 = compute_dirichlet_zeros_from_primes(24, lambda p: chi_2(p) * chi_m3(p), tmax=35.0)

    pred_hooley = (
        -ARTIN_A * explicit_osc(u, ZETA_ZEROS)
        + ARTIN_A * explicit_osc(u, z_L2)
        + (2.0 / 5.0) * ARTIN_A * explicit_osc(u, z_L3)
        - (2.0 / 5.0) * ARTIN_A * explicit_osc(u, z_L6)
        + (1.0 / 5.0) * ARTIN_A * explicit_osc(u, z_c3)
        - (1.0 / 5.0) * ARTIN_A * explicit_osc(u, z_c24)
        + (4.0 / 19.0) * ARTIN_A * explicit_osc(u, z_L5)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))

    # Panel A: Hooley time-domain reconstruction + inset cofactor bars
    m = u >= 8.0
    y_c = E_li[m] - E_li[m].mean()
    p_c = pred_hooley[m] - pred_hooley[m].mean()
    ax1.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax1.plot(u[m], y_c, color=C_GRAY, lw=1.0, alpha=0.75, label=r"Observed $\widetilde{E}_2(u)$ (centered)")
    ax1.plot(u[m], p_c, color=C_BLUE, lw=1.3, label=r"Clock-zero Hooley sum ($r = +0.695$)")
    ax1.set_xlim(8.0, 18.42)
    ax1.set_ylim(-2.35, 2.35)
    ax1.set_xlabel(r"$u = \log x$ ($x \in [3\times 10^3,\, 10^8]$)")
    ax1.set_ylabel(r"$\frac{\log x}{\sqrt{x}}(N_2(x) - A\,\mathrm{Li}(x))$ (centered)")
    ax1.set_title(r"(a) Hooley spectral reconstruction of Artin's error term")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Inset bar chart of Hooley cofactors (theory vs measured OLS)
    ax_in = ax1.inset_axes([0.53, 0.06, 0.44, 0.34])
    ax_in.set_zorder(5)
    regs = hr["hooley"]["individual_regressions"][:5]  # zeta, L2, L3, L6^new, L5
    lbls = [r"$\zeta$", r"$L_2$", r"$L_3$", r"$L_6^{\mathrm{new}}$", r"$L_5$"]
    x_pos = np.arange(len(regs))
    th_v = [r["theory_coeff"] for r in regs]
    me_v = [r["measured_coeff"] for r in regs]
    ax_in.axhline(0, color="black", lw=0.6)
    ax_in.bar(x_pos - 0.18, th_v, width=0.35, color=C_BLUE, alpha=0.88, label="Theory")
    ax_in.bar(x_pos + 0.18, me_v, width=0.35, color=C_AMBER, alpha=0.88, label="OLS")
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels(lbls, fontsize=7.0)
    ax_in.tick_params(axis="y", labelsize=6.8)
    ax_in.set_title("Hooley cofactors", fontsize=7.2, pad=2, bbox=dict(fc="white", ec="none", pad=0.8))
    ax_in.legend(loc="upper right", fontsize=6.2, frameon=False)
    ax_in.set_facecolor("white")

    # Panel B: Pure L_p Chebotarev prime races (Inert-1 - Split) / p for p = 3, 5, 7!
    # Dividing by p puts ALL THREE onto universal bias = +1, showing growing oscillation sigma(L_p)!
    z_r = {
        3: get_z(s05_1e8[1], 9.5, 60.0, 0.04),
        5: get_z(s05_1e8[3], 10.5, 35.0, 0.04),
        7: get_z(s05_1e8[5], 11.0, 20.0, 0.04),
    }
    colors_p = {3: C_BLUE, 5: C_TEAL, 7: C_RED}
    offsets = {3: 4.8, 5: 0.0, 7: -5.4}
    m_r = u >= 7.0
    for pi_idx, p in enumerate([3, 5, 7]):
        c_split = cum_race[pi_idx, 0]
        c_inert = cum_race[pi_idx, 1]
        d_split = 1.0 / (p * (p - 1))
        d_inert = 1.0 / p
        R_norm = scale_x * (c_inert / d_inert - c_split / d_split) / float(p)
        R_pred = (0.5 * Li_sqrt * scale_x) + explicit_osc(u, z_r[p])
        off = offsets[p]
        ax2.axhline(off, color="black", lw=0.6, ls=":", alpha=0.55)
        ax2.plot(u[m_r], R_norm[m_r] + off, color=colors_p[p], lw=1.2, alpha=0.88)
        ax2.plot(u[m_r], R_pred[m_r] + off, color="black", lw=0.75, ls="--", alpha=0.80)
        rc = hr["races"][str(p)]
        ax2.text(18.3, off + 1.85,
                 rf"$p={p}$: $r={rc['corr_explicit_L_p']:.3f}$, "
                 rf"$\delta_{{\mathrm{{emp}}}}={rc['emp_inert_gt_split']:.3f}$ "
                 rf"(RS ${rc['rs_inert_gt_split']:.3f}$)",
                 ha="right", va="bottom", fontsize=7.6, color=colors_p[p],
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=colors_p[p], alpha=0.88, lw=0.5))

    ax2.plot([], [], color="black", lw=0.8, ls="--", label="Explicit $L_p$ clock-zero prediction")
    ax2.set_xlim(7.0, 18.42)
    ax2.set_ylim(-9.8, 8.2)
    ax2.set_xlabel(r"$u = \log x$ ($x \in [1.1\times 10^3,\, 10^8]$)")
    ax2.set_ylabel(r"$R_p(u)/p = -\frac{\log x}{\sqrt{x}}\sum_{\ell \leq x} a_p(\ell)$ (offset)")
    ax2.set_title(r"(b) Chebotarev Inert-1 vs. Split prime races in $\mathbb{Q}(2^{1/p})$")
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "apps_fig2_hooley_and_races")


def make_fig3():
    """Fig 3: Multi-base Katz-Sarnak 1-level density & lowest-zero distribution across 200 pure cubic fields."""
    with open("data_clocks/ks_frontier_results.json") as f:
        ks = json.load(f)["katz_sarnak_L3b"]

    x_g = np.array(ks["x_grid"])
    W_emp = np.array(ks["W_emp_mean"])
    W_se = np.array(ks["W_emp_se"])
    W_usp = np.array(ks["W_USp_conv"])
    W_soe = np.array(ks["W_SOe_conv"])
    x1 = np.array(ks["first_x1_all"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Continuous Weil 1-level density
    ax1.fill_between(x_g, W_emp - 1.96 * W_se, W_emp + 1.96 * W_se, color=C_BLUE, alpha=0.22, label=r"Empirical 95% CI ($177$ fields)")
    ax1.plot(x_g, W_emp, color=C_BLUE, lw=1.8, label=r"Empirical Weil density $\widehat{W}_{\mathrm{emp}}(x)$")
    ax1.plot(x_g, W_usp, color=C_RED, lw=1.5, ls="--", label=r"$USp * G_{\sigma_x}$ (symplectic prediction)")
    ax1.plot(x_g, W_soe, color=C_AMBER, lw=1.3, ls="-.", label=r"$SO(\mathrm{even}) * G_{\sigma_x}$")
    ax1.axhline(1.0, color=C_GRAY, lw=1.0, ls=":", label=r"$U$ (unitary)")
    ax1.annotate(r"$W_{\mathrm{emp}}(0) = 0.286 \pm 0.040$" + "\n" + r"($38\sigma$ from $SO(\mathrm{even})$!)",
                 xy=(0.04, 0.30), xytext=(0.45, 0.14),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
                 fontsize=7.8, color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fff6f6", ec=C_RED, lw=0.6))
    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(0.0, 2.0)
    ax1.set_xlabel(r"Unfolded zero coordinate $x = N_{\mathrm{RVM}}(\gamma; N_b)$")
    ax1.set_ylabel(r"1-level density $W(x)$")
    ax1.set_title(r"(a) Multi-base 1-level density of $\{L_{3,b}(s)\}$ from base-$b$ clocks")
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Lowest-zero distribution x_1 + Gaussian test statistics inset
    bins = np.linspace(0.0, 1.5, 21)
    ax2.hist(x1, bins=bins, density=True, color=C_TEAL, alpha=0.58, edgecolor="white", lw=0.7,
             label=rf"Lowest zero $x_1$ ($n={len(x1)}$)")
    ax2.axvline(np.mean(x1), color=C_BLUE, lw=1.4, ls="-", label=rf"Mean $x_1 = {np.mean(x1):.3f}$")
    ax2.axvline(np.median(x1), color=C_RED, lw=1.3, ls="--", label=rf"Median $x_1 = {np.median(x1):.3f}$")
    ax2.set_xlim(0.0, 1.5)
    ax2.set_ylim(0.0, 2.55)
    ax2.set_xlabel(r"Unfolded lowest zero $x_1 = N_{\mathrm{RVM}}(\gamma_1; N_b)$")
    ax2.set_ylabel("Probability density")
    ax2.set_title(r"(b) Lowest-zero repulsion & Gaussian test $D(\phi_a)$")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    # Inset: D(phi_a) comparison for a = 0.25, 0.35, 0.50
    ax_in = ax2.inset_axes([0.50, 0.36, 0.47, 0.36])
    gt = ks["gaussian_tests"][:3]
    as_v = [g["a"] for g in gt]
    xp = np.arange(len(as_v))
    ax_in.errorbar(xp, [g["emp_mean"] for g in gt], yerr=[1.96 * g["emp_se"] for g in gt],
                   fmt="o", color=C_BLUE, ms=4, capsize=2, lw=1.1, label="Emp")
    ax_in.plot(xp, [g["USp"] for g in gt], "^--", color=C_RED, ms=4, lw=1.0, label="USp")
    ax_in.plot(xp, [g["U"] for g in gt], "s:", color=C_GRAY, ms=3.5, lw=0.9, label="U")
    ax_in.plot(xp, [g["SO_even"] for g in gt], "d-.", color=C_AMBER, ms=3.5, lw=0.9, label="SO(e)")
    ax_in.set_xticks(xp)
    ax_in.set_xticklabels([f"a={a:.2f}" for a in as_v], fontsize=6.8)
    ax_in.tick_params(axis="y", labelsize=6.8)
    ax_in.set_title(r"Test $D(\phi_a)$", fontsize=7.2, pad=2)
    ax_in.legend(loc="upper left", fontsize=6.0, frameon=False, ncol=2)
    ax_in.set_facecolor("#fafafa")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "apps_fig3_katz_sarnak_200")


def make_fig4():
    """Fig 4: Pushing beyond the conductor wall — Composite n=4,6,8,9 + L_11 (N = 2.92e14)."""
    s05_2e7 = np.fromfile("data_clocks/s05_2e7.bin", dtype=np.float64).reshape(9, U_BINS)
    s05_1e8 = np.fromfile("data_clocks/s05_1e8.bin", dtype=np.float64).reshape(9, U_BINS)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Stacked Weil-baselined spectra for L_4^new, L_6^new, L_8^new, L_9^new
    comps = [
        (r"$L_4^{\mathrm{new}} = a_4 - a_2$ ($d=2,\, N=256$)", s05_1e8[2] - s05_1e8[0], 2, 256, 1, 9.0, C_BLUE, 39.0, "18.72 / 18.66"),
        (r"$L_6^{\mathrm{new}} = a_6 - a_3 - a_2$ ($d=2,\, N=1{,}728$)", s05_1e8[4] - s05_1e8[1] - s05_1e8[0], 2, 1728, 1, 9.5, C_TEAL, 26.0, "17.21 / 17.18"),
        (r"$L_8^{\mathrm{new}} = a_8 - a_4$ ($d=4,\, N=2^{20}$)", s05_1e8[6] - s05_1e8[2], 4, 2 ** 20, 2, 10.5, C_AMBER, 13.0, "18.85 / 18.66"),
        (r"$L_9^{\mathrm{new}} = a_9 - a_3$ ($d=6,\, N=9.18\times 10^8$)", s05_1e8[7] - s05_1e8[1], 6, (2 ** 6) * (3 ** 15), 3, 11.0, C_PURPLE, 0.0, "13.88 / 13.72"),
    ]
    for label, grid, deg, Nc, rC, Uc, col, off, audit in comps:
        tc, Fc = compute_spectrum_fft(grid, U=Uc, u_cut=18.42)
        Wc = Fc.real + weil_baseline(tc, Nc, rC)
        m = (tc >= 0.0) & (tc <= 6.5)
        ax1.axhline(off, color="#aaaaaa", lw=0.5, ls=":")
        ps = 0.5 * math.sqrt(math.pi) * Uc
        ax1.plot(tc[m], 6.4 * (Wc[m] / ps) + off, color=col, lw=1.15)
        ax1.fill_between(tc[m], off, 6.4 * np.maximum(Wc[m] / ps, 0.0) + off, color=col, alpha=0.14)
        ax1.text(0.12, off + 9.3, label, fontsize=7.6, color=col, fontweight="bold",
                 bbox=dict(fc="white", ec="none", alpha=0.80, pad=0.8))
        ax1.text(6.42, off + 9.3, rf"$\int\mathcal{{W}}/\pi$: {audit}", ha="right", fontsize=7.1, color=C_GRAY,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))

    ax1.set_xlim(0.0, 6.5)
    ax1.set_ylim(-1.5, 51.5)
    ax1.set_yticks([])
    ax1.set_xlabel(r"Frequency $t$")
    ax1.set_ylabel(r"Normalized Weil spectrum $\mathcal{W}_U(t) / (\frac{\sqrt{\pi}}{2}U)$ (offset)")
    ax1.set_title(r"(a) Composite irreducible Artin spectra via Möbius inversion ($X=10^8$)")
    ax1.grid(True, axis="x")

    # Panel B: L_11 (deg 10, N = 2.92e14!) at X = 1e8 vs X = 2e7
    N11 = (2 ** 10) * (11 ** 11)
    t11_2, F11_2 = compute_spectrum_fft(s05_2e7[8], U=10.5, u_cut=16.81)
    t11, F11 = compute_spectrum_fft(s05_1e8[8], U=12.5, u_cut=18.42)
    W11_2 = F11_2.real + weil_baseline(t11_2, N11, 5)
    W11 = F11.real + weil_baseline(t11, N11, 5)
    ps11 = 0.5 * math.sqrt(math.pi) * 12.5
    ps11_2 = 0.5 * math.sqrt(math.pi) * 10.5

    m11 = (t11 >= 0.0) & (t11 <= 6.2)
    ax2.axhline(1.0, color=C_TEAL, lw=0.85, ls="--", alpha=0.8, label=r"1-zero Weil height $\frac{\sqrt{\pi}}{2}U$")
    ax2.axhline(2.0, color=C_AMBER, lw=0.85, ls=":", alpha=0.8, label=r"2-zero doublet height")
    ax2.plot(t11_2[m11], W11_2[m11] / ps11_2, color=C_GRAY, lw=1.0, ls="--", alpha=0.75,
             label=r"$X = 2\times 10^7$ ($U=10.5$)")
    ax2.plot(t11[m11], W11[m11] / ps11, color=C_RED, lw=1.35, label=r"$X = 10^8$ ($U=12.5$, $r=0.985$)")
    ax2.fill_between(t11[m11], 0.0, np.maximum(W11[m11] / ps11, 0.0), color=C_RED, alpha=0.14)

    # Annotate first isolated zero & exact Weil count audit
    ax2.annotate(r"First isolated zero" + "\n" + r"$\gamma_1 \approx 0.753$ ($0.97\times$)",
                 xy=(0.753, 0.98), xytext=(0.18, 1.55),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
                 fontsize=7.6, color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f4f8fd", ec=C_BLUE, lw=0.6))
    ax2.text(6.08, 2.66,
             r"$L_{11}(s)$: $\deg = 10$, $N_{11} = 2^{10}\!\cdot\!11^{11} \approx 2.92\times 10^{14}$" + "\n"
             + r"Weil zero audit $[0,6]$: $\frac{1}{\pi}\!\int \mathcal{W} = 21.78$ vs. $N_{\mathrm{RvM}}(6) = 21.83$ ($0.2\%$)",
             ha="right", va="top", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.30", fc="#fffdf5", ec="#ccaa55", lw=0.6))
    ax2.set_xlim(0.0, 6.2)
    ax2.set_ylim(-0.1, 2.78)
    ax2.set_xlabel(r"Frequency $t$")
    ax2.set_ylabel(r"Normalized Weil spectrum $\mathcal{W}_U(t) / (\frac{\sqrt{\pi}}{2}U)$")
    ax2.set_title(r"(b) First binary-clock spectrum of $L_{11}$ (beyond $\mathrm{lfunzeros}$)")
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "apps_fig4_conductor_wall")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 figures generated successfully.")
