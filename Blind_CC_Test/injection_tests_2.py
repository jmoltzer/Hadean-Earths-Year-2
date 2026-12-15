"""
Injection-recovery tests for the blind (Kp, P, phi0) moon search.

Paste into the notebook (or `from injection_tests import *`) after the cells that define
    flux_3d, wave, t_obs, t_ref, lam_moon, flux_m_scaled, M_p, chip_grid
See the example at the bottom of this file.

Pipeline per injection:
    inject -> clean -> build 1-D spectra -> cross-correlate each epoch with the search
    template -> sum along (Kp, P, phi0) tracks -> compare the peak with a null distribution.
"""
import numpy as np
import pandas as pd
import scipy.constants as sc
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm

c_ms = sc.c
day = 86400.0


# --------------------------------------------------------------------------------------
# Basic building blocks
# --------------------------------------------------------------------------------------
def rv_sim(K_p, v_sys, phi_0, P, t):
    phase = ((t / P) % 1) + phi_0
    return K_p * np.sin(2 * np.pi * phase) + v_sys


def kp_from_period(P, M_p_kg, inc=np.pi / 3):
    """Moon orbital velocity amplitude around the planet for period P [s] (circular orbit)."""
    sma = (sc.G * M_p_kg * P**2 / (4 * np.pi**2)) ** (1 / 3)
    return 2 * np.pi * sma / P * np.sin(inc)


def prep_template(wave_t, flux_t):
    """Sorted, finite, float copy of a template."""
    w = np.asarray(wave_t, float).ravel()
    f = np.asarray(flux_t, float).ravel()
    ok = np.isfinite(w) & np.isfinite(f)
    w, f = w[ok], f[ok]
    o = np.argsort(w)
    return w[o], f[o]


def make_mismatched(tmpl_wave, tmpl_flux, broaden_pix=3.0, depth_power=0.7):
    """A deliberately wrong search template: broadened lines and compressed depths.
    Use it so recovery is not measured with the injected template itself."""
    f = gaussian_filter1d(tmpl_flux, broaden_pix)
    f = np.sign(f) * np.abs(f) ** depth_power
    return tmpl_wave, f


def inject_rv(flux_3d, wave, rv, tmpl_wave, tmpl_flux):
    """Add the template, Doppler shifted by rv[epoch] [m/s], to every valid pixel."""
    out = flux_3d.copy()
    for i, v in enumerate(rv):
        shifted = tmpl_wave * (1 + v / c_ms)
        for ch in range(out.shape[1]):
            w = wave[ch]
            ok = np.isfinite(w) & np.isfinite(out[i, ch]) & (w > 0)
            out[i, ch, ok] += np.interp(w[ok], shifted, tmpl_flux, left=0.0, right=0.0)
    return out


def inject(flux_3d, wave, t, tmpl_wave, tmpl_flux, Kp, P, phi0):
    rv = rv_sim(Kp, 0, phi0, P, t)
    return inject_rv(flux_3d, wave, rv, tmpl_wave, tmpl_flux)


def clean(flux_inj):
    """Per night and chip: subtract a*combined + b, with the combined spectrum recomputed
    from the (possibly injected) data, so the moon is in it just like in real data."""
    combined = np.nanmean(flux_inj, axis=0)
    resid = np.full_like(flux_inj, np.nan)
    for n in range(flux_inj.shape[0]):
        for ch in range(flux_inj.shape[1]):
            y, x = flux_inj[n, ch], combined[ch]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < 2:
                continue
            A = np.column_stack([x[ok], np.ones(ok.sum())])
            a, b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
            resid[n, ch, ok] = y[ok] - a * x[ok] - b
    return resid


def throughput(signal, resid_inj, resid_null):
    """Fraction of the injected signal amplitude that survives cleaning
    (projection of the cleaned-minus-uninjected residual onto the injected signal)."""
    after = resid_inj - resid_null
    ok = np.isfinite(signal) & np.isfinite(after)
    return float(np.sum(after[ok] * signal[ok]) / np.sum(signal[ok] ** 2))


# --------------------------------------------------------------------------------------
# 1-D spectra and per-epoch cross-correlation
# --------------------------------------------------------------------------------------
def build_1d(resid, wave, chips, tmpl_wave, tmpl_flux, resample=False, pad=1):
    """Concatenate chips (NaN-padded) into one spectrum per epoch plus the matching template.

    resample=False : your original layout (native pixels, one median dv_pix for all chips)
    resample=True  : every chip is interpolated onto one common uniform ln(lambda) grid, so a
                     lag of one pixel is exactly c*dlnlam for every chip.
    Returns flux_1d (n_epochs, N), fm (N,), dv_pix [m/s], wave_1d (N,)
    """
    n_n = resid.shape[0]
    f_parts = [[] for _ in range(n_n)]
    w_parts = []

    if resample:
        d = []
        for ch in chips:
            w = wave[ch]
            lw = np.sort(np.log(w[np.isfinite(w) & (w > 0)]))
            d.append(np.diff(lw))
        dlnlam = np.nanmedian(np.abs(np.concatenate(d)))

    for j, ch in enumerate(chips):
        w = wave[ch]
        ok_w = np.isfinite(w) & (w > 0)
        if resample:
            lw = np.log(w[ok_w])
            order = np.argsort(lw)
            lw = lw[order]
            grid = np.arange(lw[0], lw[-1], dlnlam)
            lam = np.exp(grid)
            for n in range(n_n):
                y = resid[n, ch][ok_w][order]
                okf = np.isfinite(y)
                if okf.sum() > 1:
                    f_parts[n].append(np.interp(grid, lw[okf], y[okf], left=np.nan, right=np.nan))
                else:
                    f_parts[n].append(np.full(grid.size, np.nan))
            w_parts.append(lam)
        else:
            for n in range(n_n):
                f_parts[n].append(resid[n, ch].astype(float))
            w_parts.append(np.where(ok_w, w, np.nan))
        if j != len(chips) - 1:
            for n in range(n_n):
                f_parts[n].append(np.full(pad, np.nan))
            w_parts.append(np.full(pad, np.nan))

    wave_1d = np.concatenate(w_parts)
    flux_1d = np.array([np.concatenate(p) for p in f_parts])

    fm = np.interp(wave_1d, tmpl_wave, tmpl_flux, left=0.0, right=0.0)  # NaN wave -> NaN
    if resample:
        dv_pix = c_ms * dlnlam
    else:
        dv_pix = c_ms * np.nanmedian(np.abs(np.diff(np.log(wave_1d))))

    # normalise per epoch, gaps contribute nothing to the correlation
    mu = np.nanmean(flux_1d, axis=1, keepdims=True)
    sd = np.nanstd(flux_1d, axis=1, keepdims=True)
    sd[sd == 0] = np.nan
    flux_1d = (flux_1d - mu) / sd
    flux_1d[~np.isfinite(flux_1d)] = 0.0

    fm = (fm - np.nanmean(fm)) / np.nanstd(fm)
    fm[~np.isfinite(fm)] = 0.0
    return flux_1d, fm, dv_pix, wave_1d


def correlate_nights(flux_1d, fm):
    corr = np.array([correlate(f, fm, mode="full", method="fft") for f in flux_1d])
    zero_lag = len(fm) - 1
    return corr, zero_lag


def process(resid, wave, chips, search_tmpl, resample=False):
    """resid (n_epochs, n_chips, n_pix) -> corr_nights, dv_pix, zero_lag"""
    flux_1d, fm, dv_pix, _ = build_1d(resid, wave, chips, *search_tmpl, resample=resample)
    corr, zero_lag = correlate_nights(flux_1d, fm)
    return corr, dv_pix, zero_lag


# --------------------------------------------------------------------------------------
# Blind (Kp, P, phi0) search
# --------------------------------------------------------------------------------------
def blind_search(corr_nights, t, Kp_grid, P_grid, phi0_grid, dv_pix, zero_lag, p_chunk=256):
    """cube[ik, ip, iphi] = sum over epochs of the CCF at the lag set by (Kp, P, phi0)."""
    n_n, n_lag = corr_nights.shape
    cube = np.empty((len(Kp_grid), len(P_grid), len(phi0_grid)), dtype=np.float32)
    nidx = np.arange(n_n)[None, None, :]
    for p0 in range(0, len(P_grid), p_chunk):
        Pc = P_grid[p0:p0 + p_chunk]
        phase = (t[None, :] / Pc[:, None]) % 1                              # (nP, nN)
        s = np.sin(2 * np.pi * (phase[:, None, :] + phi0_grid[None, :, None]))  # (nP, nphi, nN)
        for ik, Kp in enumerate(Kp_grid):
            idx = zero_lag + np.rint(Kp * s / dv_pix).astype(np.intp)
            valid = (idx >= 0) & (idx < n_lag)
            vals = corr_nights[nidx, np.clip(idx, 0, n_lag - 1)]
            cube[ik, p0:p0 + len(Pc), :] = np.where(valid, vals, 0.0).sum(axis=-1)
    return cube


def cube_value(corr_nights, t, Kp, P, phi0, dv_pix, zero_lag):
    """Summed CCF at one exact (Kp, P, phi0), independent of the grid spacing."""
    n_n, n_lag = corr_nights.shape
    rv = rv_sim(Kp, 0.0, phi0, P, t)
    idx = zero_lag + np.rint(rv / dv_pix).astype(int)
    valid = (idx >= 0) & (idx < n_lag)
    return float(np.where(valid, corr_nights[np.arange(n_n), np.clip(idx, 0, n_lag - 1)], 0.0).sum())


def make_grids(Kp_max=50e3, n_Kp=301, P_min=1 * day, P_max=10 * day, n_P=1600, n_phi=100):
    """Default grids for sweeps. The P grid must be fine enough that the phase error
    t * df stays small for the epochs farthest from t_ref (half-span ~80 d here):
    df = (1/P_min - 1/P_max)/n_P, phase error = 80 d * df. n_P = 600 gives ~0.12 cycles.
    For the final run use your full grids."""
    return dict(
        Kp=np.linspace(0.0, Kp_max, n_Kp),
        P=1 / np.linspace(1 / P_min, 1 / P_max, n_P),   # uniform in frequency, like yours
        phi0=np.linspace(0.001, 1.0, n_phi),
    )


def kepler_mask(grids, M_p_kg, Kp_min=3e3):
    """(nKp, nP) boolean: True where Kp_min <= Kp <= the Keplerian maximum (sin i = 1) for that P.
    Kp_max = (2 pi G M / P)^(1/3). Removes physically impossible cells and reduces trials.
    Kp_min removes the quasi-static cells: a track that barely moves is indistinguishable from
    the static residuals (and is largely removed by the cleaning), and shuffling the epochs
    does not change it, so it has no usable null distribution."""
    kmax = (2 * np.pi * sc.G * M_p_kg / grids["P"]) ** (1 / 3)
    Kp = grids["Kp"][:, None]
    return (Kp >= Kp_min) & (Kp <= kmax[None, :])


def cell_stats(corr_null, t, grids, dv_pix, zero_lag, n_perm=300, seed=100):
    """Per-cell mean and std of the cube over shuffled epochs (use a DIFFERENT seed from
    null_maxima, so the cells used for normalising and for the max are independent)."""
    rng = np.random.default_rng(seed)
    s1 = s2 = 0.0
    for _ in range(n_perm):
        perm = rng.permutation(corr_null.shape[0])
        cube = blind_search(corr_null[perm], t, grids["Kp"], grids["P"], grids["phi0"],
                            dv_pix, zero_lag).astype(np.float64)
        s1 = s1 + cube
        s2 = s2 + cube ** 2
    mu = s1 / n_perm
    sd = np.sqrt(np.maximum(s2 / n_perm - mu ** 2, 0.0))
    # floor: guards against cells whose value hardly changes under shuffling
    return mu, np.maximum(sd, 0.3 * np.median(sd))


def _score(cube, cell_mu=None, cell_sd=None, mask=None):
    """Cube -> score cube: optional per-cell z, optional Kepler mask (-inf outside)."""
    z = cube.astype(np.float64)
    if cell_mu is not None:
        z = (z - cell_mu) / cell_sd
    if mask is not None:
        z = np.where(mask[:, :, None], z, -np.inf)
    return z


# --------------------------------------------------------------------------------------
# Null distribution (shuffled epochs) and injection sweep
# --------------------------------------------------------------------------------------
def null_maxima(corr_null, t, grids, dv_pix, zero_lag, n_perm=300, seed=0,
                cell_mu=None, cell_sd=None, mask=None):
    """Max of the cube when the epoch -> phase assignment is shuffled. This destroys any
    coherent moon track but keeps the noise, and includes the whole search grid (trials)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_perm)
    for k in range(n_perm):
        perm = rng.permutation(corr_null.shape[0])
        cube = blind_search(corr_null[perm], t, grids["Kp"], grids["P"], grids["phi0"], dv_pix, zero_lag)
        out[k] = _score(cube, cell_mu, cell_sd, mask).max()
    return out


def make_injection_params(n, M_p_kg, rng, P_range=(2 * day, 8 * day), inc=np.pi / 3):
    """Random (Kp, P, phi0) with Kp tied to P through Kepler's law."""
    P = np.exp(rng.uniform(np.log(P_range[0]), np.log(P_range[1]), n))
    phi0 = rng.uniform(0.0, 1.0, n)
    Kp = np.array([kp_from_period(p, M_p_kg, inc) for p in P])
    return list(zip(Kp, P, phi0))


def _circ_diff(a, b):
    d = (a - b) % 1.0
    return min(d, 1 - d)


def run_sweep(flux_3d, wave, t, chips, tmpl_wave, tmpl_flux, R_grid, R_ref,
              injection_params, search_tmpl, grids, null_max, resample=False,
              tol_Kp=3e3, tol_P_frac=0.05, tol_phi=0.1, sigma_detect=3.0, verbose=True,
              cell_mu=None, cell_sd=None, mask=None):
    """One record per (R_m, injection). tmpl_flux must be the template for radius R_ref."""
    base = np.where(np.isfinite(flux_3d), 0.0, np.nan)      # zeros with the data's NaN mask
    resid_null = clean(flux_3d)
    corr_null, dv_pix, zero_lag = process(resid_null, wave, chips, search_tmpl, resample)
    null_mu, null_sd = np.mean(null_max), np.std(null_max)

    records = []
    for R in R_grid:
        tmpl = tmpl_flux * (R / R_ref) ** 2                  # epsilon ~ R_m^2
        for j, (Kp, P, phi0) in enumerate(injection_params):
            signal = inject(base, wave, t, tmpl_wave, tmpl, Kp, P, phi0)
            resid = clean(flux_3d + signal)
            thr = throughput(signal, resid, resid_null)

            corr, dv_pix, zero_lag = process(resid, wave, chips, search_tmpl, resample)
            cube = blind_search(corr, t, grids["Kp"], grids["P"], grids["phi0"], dv_pix, zero_lag)
            score = _score(cube, cell_mu, cell_sd, mask)
            ik, ip, iph = np.unravel_index(np.argmax(score), score.shape)
            peak = float(score[ik, ip, iph])
            # significance at the TRUE orbit (single cell, no trials factor)
            kt = np.argmin(np.abs(grids["Kp"] - Kp))
            pt = np.argmin(np.abs(grids["P"] - P))
            ft = np.argmin([_circ_diff(p_, phi0) for p_ in grids["phi0"]])
            z_known = (float((cube[kt, pt, ft] - cell_mu[kt, pt, ft]) / cell_sd[kt, pt, ft])
                       if cell_mu is not None else np.nan)
            best = (grids["Kp"][ik], grids["P"][ip], grids["phi0"][iph])
            val_true = cube_value(corr, t, Kp, P, phi0, dv_pix, zero_lag)

            p_emp = (1 + np.sum(null_max >= peak)) / (1 + len(null_max))
            z_null = (peak - null_mu) / null_sd
            sigma_emp = float(norm.isf(p_emp))
            detected = (z_null >= sigma_detect)
            located = (abs(best[0] - Kp) < tol_Kp
                       and abs(best[1] - P) / P < tol_P_frac
                       and _circ_diff(best[2], phi0) < tol_phi)
            records.append(dict(
                R_m=R, eps_scale=(R / R_ref) ** 2, inj=j,
                Kp_inj=Kp / 1e3, P_inj=P / day, phi0_inj=phi0,
                Kp_best=best[0] / 1e3, P_best=best[1] / day, phi0_best=best[2],
                peak=peak, val_at_true=val_true, z_known=z_known, z_null=z_null,
                sigma_emp=sigma_emp, throughput=thr,
                detected=detected, recovered=bool(detected and located),
            ))
            if verbose:
                r = records[-1]
                print(f"R={R:6.2f} #{j}: Kp {r['Kp_inj']:.1f}->{r['Kp_best']:.1f}  "
                      f"P {r['P_inj']:.2f}->{r['P_best']:.2f}  z={z_null:5.1f}  "
                      f"thr={thr:.2f}  recovered={r['recovered']}")
    return pd.DataFrame(records)


def summarize(df):
    g = df.groupby("R_m")
    return pd.DataFrame(dict(
        recovered_frac=g["recovered"].mean(),
        detected_frac=g["detected"].mean(),
        median_z=g["z_null"].median(),
        median_z_known=g["z_known"].median(),
        median_throughput=g["throughput"].median(),
    ))


def plot_sweep(df):
    import matplotlib.pyplot as plt
    s = summarize(df)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].semilogx(s.index, s.recovered_frac, "o-", label="recovered")
    ax[0].semilogx(s.index, s.detected_frac, "s--", label="detected")
    ax[0].set_xlabel("R_moon [R_earth]"); ax[0].set_ylabel("fraction"); ax[0].legend()
    ax[1].loglog(s.index ** 2, np.clip(s.median_z, 1e-2, None), "o-")
    ax[1].set_xlabel("R_moon$^2$ [R_earth$^2$]"); ax[1].set_ylabel("median z vs null")
    ax[2].semilogx(s.index, s.median_throughput, "o-")
    ax[2].set_xlabel("R_moon [R_earth]"); ax[2].set_ylabel("signal throughput of cleaning")
    ax[2].set_ylim(0, 1.1)
    plt.tight_layout(); plt.show()


# --------------------------------------------------------------------------------------
# Check that lag <-> velocity is consistent (injection + correlation only, no cleaning)
# --------------------------------------------------------------------------------------
def _parabolic_peak(x, y, i):
    if i <= 0 or i >= len(y) - 1:
        return x[i]
    denom = y[i - 1] - 2 * y[i] + y[i + 1]
    return x[i] if denom == 0 else x[i] + 0.5 * (y[i - 1] - y[i + 1]) / denom * (x[1] - x[0])


def velocity_scale_check(flux_3d, wave, chips, tmpl_wave, tmpl_flux, v0=20e3,
                         resample=False, win=60e3):
    """Inject a constant velocity v0 into zeros (no cleaning, which would remove a static
    signal) and read the CCF peak back, for all chips together and chip by chip.
    A recovered velocity that differs from v0 points at the dv_pix / sign convention."""
    base = np.where(np.isfinite(flux_3d), 0.0, np.nan)
    sig = inject_rv(base, wave, np.full(flux_3d.shape[0], v0), tmpl_wave, tmpl_flux)
    rows = {}
    for label, cl in [("all", list(chips))] + [(f"chip {c}", [c]) for c in chips]:
        corr, dv_pix, zero_lag = process(sig, wave, cl, (tmpl_wave, tmpl_flux), resample)
        stack = corr.sum(axis=0)
        v = (np.arange(stack.size) - zero_lag) * dv_pix
        sel = np.where(np.abs(v) < win)[0]
        i = sel[np.argmax(stack[sel])]
        rows[label] = dict(v_injected_kms=v0 / 1e3,
                           v_recovered_kms=_parabolic_peak(v, stack, i) / 1e3,
                           dv_pix_kms=dv_pix / 1e3)
    out = pd.DataFrame(rows).T
    out["ratio"] = out.v_recovered_kms / out.v_injected_kms
    return out


# --------------------------------------------------------------------------------------
# Example use (notebook variables)
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    pass
    # t        = t_obs - t_ref                                  # [s]
    # chips    = chip_grid                                      # [9, 10, 11, 12, 13, 14]
    # tw, tf   = prep_template(lam_moon, flux_m_scaled)         # template for R_m = 50 R_earth
    # R_ref    = 50.0
    # M_p_kg   = M_p.value
    #
    # # 0) does lag <-> velocity come back correctly? (try resample=True as well)
    # print(velocity_scale_check(flux_3d, wave, chips, tw, tf, v0=20e3, resample=False))
    # print(velocity_scale_check(flux_3d, wave, chips, tw, tf, v0=20e3, resample=True))
    #
    # # 1) null distribution from the uninjected data, shuffled epochs
    # grids    = make_grids()
    # search_t = (tw, tf)                                       # or make_mismatched(tw, tf)
    # corr0, dv0, z0 = process(clean(flux_3d), wave, chips, search_t, resample=False)
    # mask     = kepler_mask(grids, M_p_kg)                      # optional
    # mu, sd   = cell_stats(corr0, t, grids, dv0, z0, n_perm=300)   # optional per-cell z
    # null_max = null_maxima(corr0, t, grids, dv0, z0, n_perm=1000,
    #                        cell_mu=mu, cell_sd=sd, mask=mask)
    #
    # # 2) sweep radius and (Kp, P, phi0)
    # rng      = np.random.default_rng(1)
    # inj      = make_injection_params(5, M_p_kg, rng)
    # R_grid   = np.logspace(np.log10(0.3), np.log10(50), 8)
    # df = run_sweep(flux_3d, wave, t, chips, tw, tf, R_grid, R_ref, inj, search_t, grids,
    #                null_max, resample=True, cell_mu=mu, cell_sd=sd, mask=mask)
    # print(summarize(df)); plot_sweep(df)
