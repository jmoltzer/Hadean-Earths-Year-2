#!/usr/bin/env python3
"""
Blind (Kp, P, phi0) cross-correlation: injection-recovery pipeline
===================================================================

Stages
------
 1. load_dataset / load_template      I/O (epochs sorted chronologically by header MJD)
 2. build_moon_signal                 template line contrast relative to the planet continuum
 3. injection_signal                  Doppler-shifted, epoch-by-epoch injection
 4. make_residuals                    reference removal (a*ref + b per epoch/chip)
 5. per_epoch_ccf                     exact velocity-grid CCF per epoch (no pixel-lag approximation)
 6. blind_search                      (Kp, P, phi0) search, streaming statistics, low memory
 7. standard_scan                     known-ephemeris Kp-v map from the *same* per-epoch CCFs
 8. run_pipeline / run_scan           single run (+ noise-only control) and injection-recovery scans

Usage
-----
    python injection_pipeline.py --dump-config cfg.json      # write default config, edit paths
    python injection_pipeline.py --config cfg.json --out results/
    python injection_pipeline.py --config cfg.json --out results/ --scan 0.5,1,2 --n-trials 5
    python injection_pipeline.py --synthetic --out /tmp/synth   # self-test, no data needed

Conventions
-----------
 * SI units for velocities (m/s) and times (s); wavelengths in nm; phases in cycles.
 * rv(t) = v_sys + Kp * sin(2 pi (t / P + phi0)),  t measured from the mean epoch.
 * Positive velocity = redshift.  Data line at lam0 (1 + v/c); the CCF is
   CCF(v) = sum_pix d(lam) * T(lam / (1 + v/c)), so it peaks at +v for a source moving at +v.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
import warnings
from dataclasses import dataclass, field, asdict, is_dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from astropy import constants as const
from scipy.ndimage import gaussian_filter1d, percentile_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = const.c.value          # m/s
DAY = 86400.0              # s
log = logging.getLogger("injection")


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class DataConfig:
    fits_path: str = "/data2/moltzer/HadeanEarths2/betapicb_spectra_individual_epochs.fits"
    dates: list = field(default_factory=lambda: [
        "20241016", "20241021", "20250126", "20250110", "20250107", "20250228",
        "20250304", "20250308", "20250226", "20250320", "20250325"])
    time_key: str = "MJD-OBS"
    chips: list = field(default_factory=lambda: [9, 10, 11, 12, 13, 14])   # used in the search


@dataclass
class TemplateConfig:
    path: str = "/data2/moltzer/HadeanEarths2/cloudy_Hadean_moon_model_2e-6_conv.fits"
    hdu: int = 1
    wave_col: str = "WAVELENGTH"
    flux_col: str = "FLUX"
    flux_to_per_nm: float = 1.0        # multiply FLUX by this to get erg/s/cm^2/nm (see note in build_moon_signal)
    continuum_percentile: float = 99.0
    continuum_window: int = 1500       # template pixels


@dataclass
class InjectionConfig:
    scale: float = 1.0                 # extra multiplier on the physical signal (0 = no injection)
    R_moon_rearth: float = 5.0
    R_planet_rjup: float = 1.37
    M_planet_mjup: float = 11.73
    T_planet: float = 1629.0           # K, featureless blackbody
    P_days: float = 4.29
    phi0: float = 0.43
    inc_deg: float = 60.0
    v_sys: float = 0.0                 # m/s
    dilute_by_continuum: bool = True   # eps/(1+eps): data normalised by total (planet+moon) continuum
    chips: Optional[list] = None       # None = inject in all chips


@dataclass
class AnalysisConfig:
    reference: str = "original"        # "original" (FLUX_COMBINED, as in the notebook) | "mean" | "median" | "wmean"
    v_window: float = 100e3            # m/s, half-width of the per-epoch CCF
    v_step: float = 1e3                # m/s
    resolution: float = 1e5            # instrument R (only used for grid diagnostics)


@dataclass
class GridConfig:
    kp_min: float = 0.0
    kp_max: float = 50e3
    kp_step: float = 500.0             # m/s
    p_min_days: float = 1.0
    p_max_days: float = 10.0
    max_rv_err: float = 1e3            # m/s: worst-case RV mismatch tolerated from P and phi0 grid spacing
    n_P: Optional[int] = None          # override auto grid
    n_phi0: Optional[int] = None       # override auto grid
    insert_truth: bool = False         # notebook inserted P_inj into the grid; off = honest off-grid test


@dataclass
class RunConfig:
    run_control: bool = True           # noise-only search for empirical significance
    keep_cube: bool = False            # keep full (Kp,P,phi0) cube as float32 (large!)
    rv_tol: float = 1.5e3              # m/s: recovered if RMS RV difference at the epochs is below this
    seed: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    run: RunConfig = field(default_factory=RunConfig)


def _update(obj, d):
    for k, v in d.items():
        cur = getattr(obj, k)
        if is_dataclass(cur):
            _update(cur, v)
        else:
            setattr(obj, k, v)
    return obj


def load_config(path: Optional[str]) -> Config:
    cfg = Config()
    if path:
        _update(cfg, json.loads(Path(path).read_text()))
    return cfg


# =============================================================================
# Containers
# =============================================================================
@dataclass
class Dataset:
    wave: np.ndarray            # (n_chips, n_pix) nm
    flux: np.ndarray            # (n_epochs, n_chips, n_pix) continuum-normalised
    err: np.ndarray
    flux_combined: np.ndarray   # (n_chips, n_pix)
    t: np.ndarray               # (n_epochs,) s from mean epoch, ascending
    dates: list


@dataclass
class Truth:
    Kp: float
    P: float
    phi0: float
    v_sys: float = 0.0

    def rv(self, t):
        return rv_curve(t, self.Kp, self.P, self.phi0, self.v_sys)


@dataclass
class Grids:
    kp: np.ndarray
    P: np.ndarray
    phi0: np.ndarray
    v: np.ndarray
    report: dict


@dataclass
class SearchResult:
    kp: np.ndarray
    P: np.ndarray
    phi0: np.ndarray
    max_kp_P: np.ndarray
    max_kp_phi: np.ndarray
    max_P_phi: np.ndarray
    peak: float
    best: tuple
    mean: float
    std: float
    median: float
    n_trials: int
    slice_truth: Optional[np.ndarray] = None
    cube: Optional[np.ndarray] = None
    norm_total: float = np.nan

    def z(self, x, ref: Optional["SearchResult"] = None):
        r = ref or self
        return (x - r.median) / r.std


# =============================================================================
# Physics helpers
# =============================================================================
def rv_curve(t, Kp, P, phi0, v_sys=0.0):
    return v_sys + Kp * np.sin(2 * np.pi * (np.asarray(t) / P + phi0))


def planck_lambda_cgs(wave_nm, T):
    """B_lambda in erg/s/cm^2/cm/sr for wavelength in nm."""
    h, c, kb = const.h.cgs.value, const.c.cgs.value, const.k_B.cgs.value
    lam = np.asarray(wave_nm, float) * 1e-7
    return 2 * h * c**2 / lam**5 / np.expm1(h * c / (lam * kb * T))


def moon_orbit(M_planet_mjup, P_days, inc_deg):
    """Semi-major axis (m) and RV semi-amplitude (m/s) of a circular orbit around the planet."""
    M = M_planet_mjup * const.M_jup.value
    P = P_days * DAY
    a = (const.G.value * M * P**2 / (4 * np.pi**2)) ** (1 / 3)
    return a, 2 * np.pi * a / P * np.sin(np.radians(inc_deg))


def nominal_truth(inj: InjectionConfig) -> Truth:
    _, Kp = moon_orbit(inj.M_planet_mjup, inj.P_days, inj.inc_deg)
    return Truth(Kp, inj.P_days * DAY, inj.phi0, inj.v_sys)


# =============================================================================
# I/O
# =============================================================================
def load_dataset(cfg: DataConfig) -> Dataset:
    from astropy.io import fits
    flux, err, mjd = [], [], []
    with fits.open(cfg.fits_path) as hdul:
        wave = np.array(hdul["WAVE"].data, float)
        combined = np.array(hdul["FLUX_COMBINED"].data, float)
        for d in cfg.dates:
            flux.append(np.array(hdul[f"FLUX_{d}"].data, float))
            err.append(np.array(hdul[f"ERR_{d}"].data, float))
            mjd.append(float(hdul[f"FLUX_{d}"].header[cfg.time_key]))
    mjd = np.array(mjd)
    order = np.argsort(mjd)                       # the `dates` list in the notebook is not chronological
    t = (mjd[order] - mjd.mean()) * DAY
    return Dataset(wave, np.stack(flux)[order], np.stack(err)[order], combined, t,
                   [cfg.dates[i] for i in order])


def load_template(cfg: TemplateConfig):
    from astropy.io import fits
    with fits.open(cfg.path) as hdul:
        data = hdul[cfg.hdu].data
        w = np.asarray(data[cfg.wave_col], float).ravel()
        f = np.asarray(data[cfg.flux_col], float).ravel() * cfg.flux_to_per_nm
    ok = np.isfinite(w) & np.isfinite(f)
    w, f = w[ok], f[ok]
    idx = np.argsort(w)
    return w[idx], f[idx]


# =============================================================================
# Signal construction and injection
# =============================================================================
def build_moon_signal(tw, tf, inj: InjectionConfig, tcfg: TemplateConfig):
    """
    Moon line contrast in units of the planet continuum.

        eps(lam)  = (F_moon_cont / F_planet) * (R_m / R_p)^2
        signal    = eps * (F_moon / F_moon_cont - 1)          [/ (1 + eps) if dilute_by_continuum]

    All arrays (wavelength, flux, continuum, planet flux) share ONE sorted/filtered grid.
    UNITS: planet flux is erg/s/cm^2/nm (pi*B_lambda*1e-7). The template FLUX column must be in
    the same per-wavelength unit (pRT's native output is per Hz: convert via flux_to_per_nm).
    """
    cont = percentile_filter(tf, percentile=tcfg.continuum_percentile,
                             size=tcfg.continuum_window, mode="nearest")
    ok = np.isfinite(cont) & (cont > 0)
    tw, tf, cont = tw[ok], tf[ok], cont[ok]
    dlam = np.median(np.diff(tw))
    log.info("Template: %d px, %.1f-%.1f nm, continuum window = %.2f nm",
             tw.size, tw[0], tw[-1], tcfg.continuum_window * dlam)

    flux_p = np.pi * planck_lambda_cgs(tw, inj.T_planet) * 1e-7
    area = ((inj.R_moon_rearth * const.R_earth) / (inj.R_planet_rjup * const.R_jup)).decompose().value ** 2
    eps = area * cont / flux_p
    signal = eps * (tf / cont - 1.0)
    if inj.dilute_by_continuum:
        signal = signal / (1.0 + eps)
    log.info("eps: median %.4g, (R_m/R_p)^2 = %.4g, dilution applied: %s",
             np.nanmedian(eps), area, inj.dilute_by_continuum)
    return tw, signal, eps


def injection_signal(wave, t, tw, tsig, truth: Truth, scale=1.0, chips=None):
    """Additive signal (n_epochs, n_chips, n_pix): scale * T(lam / (1 + rv/c)) at each epoch."""
    rv = truth.rv(t)
    n_e, (n_c, n_p) = len(t), wave.shape
    sig = np.zeros((n_e, n_c, n_p))
    for c in (range(n_c) if chips is None else chips):
        lam = wave[c]
        ok = np.isfinite(lam) & (lam > 0)
        for e in range(n_e):
            sig[e, c, ok] = scale * np.interp(lam[ok] / (1 + rv[e] / C), tw, tsig, left=0.0, right=0.0)
    return sig, rv


# =============================================================================
# Reference removal
# =============================================================================
def reference_spectrum(flux, err, mode, flux_combined):
    if mode == "original":
        return flux_combined
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if mode == "mean":
            return np.nanmean(flux, axis=0)
        if mode == "median":
            return np.nanmedian(flux, axis=0)
        if mode == "wmean":
            w = np.where(np.isfinite(flux) & np.isfinite(err) & (err > 0), 1 / err**2, 0.0)
            return np.nansum(w * np.nan_to_num(flux), axis=0) / np.where(w.sum(0) > 0, w.sum(0), np.nan)
    raise ValueError(f"unknown reference mode {mode!r}")


def remove_reference(flux, ref, min_pix=50):
    """Per epoch/chip least squares: flux = a * ref + b; returns residuals, a, b."""
    n_e, n_c, _ = flux.shape
    resid = np.full_like(flux, np.nan)
    a = np.full((n_e, n_c), np.nan)
    b = np.full((n_e, n_c), np.nan)
    for e in range(n_e):
        for c in range(n_c):
            y, x = flux[e, c], ref[c]
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < min_pix:
                continue
            A = np.column_stack([x[ok], np.ones(ok.sum())])
            a[e, c], b[e, c] = np.linalg.lstsq(A, y[ok], rcond=None)[0]
            resid[e, c, ok] = y[ok] - A @ np.array([a[e, c], b[e, c]])
    return resid, a, b


def make_residuals(data: Dataset, signal, acfg: AnalysisConfig):
    flux_inj = data.flux + signal                    # NaNs stay NaN
    ref = reference_spectrum(flux_inj, data.err, acfg.reference, data.flux_combined)
    return remove_reference(flux_inj, ref)


# =============================================================================
# Per-epoch CCF (exact velocity grid)
# =============================================================================
def per_epoch_ccf(wave, resid, tw, tsig, chips, v_grid):
    """
    Matched-filter CCF per epoch, summed over chips with inverse-variance weights:
        S_e(v) = sum_chips (1/sigma_c^2) sum_pix d(lam) T(lam/(1+v/c))
        N_e(v) = sum_chips (1/sigma_c^2) sum_pix T^2          (white-noise variance of S_e)
    Template is in physical line-depth units, so S/sqrt(N) is an SNR under white noise.
    """
    n_e, nv = resid.shape[0], len(v_grid)
    ccf, nrm = np.zeros((n_e, nv)), np.zeros((n_e, nv))
    fac = 1.0 / (1.0 + v_grid / C)
    for c in chips:
        lam = wave[c]
        for e in range(n_e):
            d = resid[e, c]
            good = np.isfinite(lam) & np.isfinite(d) & (lam > 0)
            if good.sum() < 100:
                continue
            lg, dg = lam[good], d[good]
            dg = dg - dg.mean()
            sig = 1.4826 * np.median(np.abs(dg - np.median(dg)))        # robust sigma
            if not np.isfinite(sig) or sig <= 0:
                continue
            w = 1.0 / sig**2
            i0 = max(np.searchsorted(tw, lg.min() * fac.min()) - 1, 0)
            i1 = np.searchsorted(tw, lg.max() * fac.max()) + 1
            x = lg[None, :] * fac[:, None]                              # (nv, npix)
            m = np.interp(x.ravel(), tw[i0:i1], tsig[i0:i1], left=0.0, right=0.0).reshape(x.shape)
            m -= m.mean(axis=1, keepdims=True)      # zero-mean over the same pixels as the data
            ccf[e] += w * (m @ dg)
            nrm[e] += w * np.einsum("ij,ij->i", m, m)
    return ccf, nrm


def truth_score(ccf, v_grid, rv):
    return float(sum(np.interp(rv[e], v_grid, ccf[e]) for e in range(len(rv))))


# =============================================================================
# Grids
# =============================================================================
def build_grids(gcfg: GridConfig, acfg: AnalysisConfig, t, truth: Optional[Truth] = None) -> Grids:
    t_half = float(np.max(np.abs(t)))
    kp = np.arange(gcfg.kp_min, gcfg.kp_max + 1e-9, gcfg.kp_step)
    dphi = gcfg.max_rv_err / (2 * np.pi * gcfg.kp_max)            # tolerated phase error (cycles)
    n_phi0 = gcfg.n_phi0 or int(np.ceil(1.0 / (2 * dphi)))
    phi0 = np.linspace(0.0, 1.0, n_phi0, endpoint=False)
    f_lo, f_hi = 1 / (gcfg.p_max_days * DAY), 1 / (gcfg.p_min_days * DAY)
    n_P = gcfg.n_P or int(np.ceil((f_hi - f_lo) / (2 * dphi / t_half))) + 1
    P = np.sort(1.0 / np.linspace(f_lo, f_hi, n_P))
    if gcfg.insert_truth and truth is not None:
        P = np.sort(np.append(P, truth.P))
    v = np.arange(-acfg.v_window, acfg.v_window + 1e-9, acfg.v_step)
    if kp.max() > v.max():
        raise ValueError("v_window must exceed kp_max")

    df = (f_hi - f_lo) / (n_P - 1)
    rep = dict(
        n_kp=len(kp), n_P=len(P), n_phi0=n_phi0, n_trials=len(kp) * len(P) * n_phi0,
        t_half_days=t_half / DAY,
        worst_rv_err_kp=0.5 * gcfg.kp_step,
        worst_rv_err_phi0=0.5 * (1 / n_phi0) * 2 * np.pi * gcfg.kp_max,
        worst_rv_err_P=0.5 * df * t_half * 2 * np.pi * gcfg.kp_max,
        fwhm=C / acfg.resolution,
    )
    for k in ("worst_rv_err_kp", "worst_rv_err_phi0", "worst_rv_err_P"):
        if rep[k] > 0.5 * rep["fwhm"]:
            log.warning("%s = %.2f km/s exceeds half an instrument FWHM (%.2f km/s): grid too coarse",
                        k, rep[k] / 1e3, rep["fwhm"] / 2e3)
    log.info("Grid: %d Kp x %d P x %d phi0 = %.3g trials; worst-case RV error from grid spacing "
             "Kp/phi0/P = %.2f/%.2f/%.2f km/s (FWHM %.2f km/s)", len(kp), len(P), n_phi0, rep["n_trials"],
             rep["worst_rv_err_kp"] / 1e3, rep["worst_rv_err_phi0"] / 1e3, rep["worst_rv_err_P"] / 1e3,
             rep["fwhm"] / 1e3)
    return Grids(kp, P, phi0, v, rep)


# =============================================================================
# Blind search
# =============================================================================
def blind_search(ccf, t, grids: Grids, truth_P: Optional[float] = None,
                 keep_cube=False, seed=0) -> SearchResult:
    """
    score(Kp, P, phi0) = sum_e CCF_e( rv_e ),  rv_e = Kp sin(2 pi (t_e/P + phi0)),
    with linear interpolation in velocity. Loops over P; vectorised over (Kp, phi0, epoch).
    Global mean/std are accumulated on the fly, the median from a random subsample, so the full
    cube never has to be held in memory (set keep_cube to store it as float32).
    """
    kp, P, phi0, v = grids.kp, grids.P, grids.phi0, grids.v
    n_e, nv = ccf.shape
    nK, nP, nPhi = len(kp), len(P), len(phi0)
    dv, v0 = v[1] - v[0], v[0]
    e_idx = np.arange(n_e)[None, None, :]
    rng = np.random.default_rng(seed)

    max_kp_P = np.empty((nK, nP), np.float32)
    max_kp_phi = np.full((nK, nPhi), -np.inf, np.float32)
    max_P_phi = np.empty((nP, nPhi), np.float32)
    cube = np.empty((nK, nP, nPhi), np.float32) if keep_cube else None
    ip_truth = int(np.argmin(np.abs(P - truth_P))) if truth_P is not None else None
    slice_truth = None
    peak, best = -np.inf, None
    s1 = s2 = 0.0
    sample = []
    t0 = time.time()
    for ip, Pi in enumerate(P):
        S = np.sin(2 * np.pi * ((t / Pi) % 1.0)[None, :] + 2 * np.pi * phi0[:, None])   # (nPhi, nE)
        x = (kp[:, None, None] * S[None] - v0) / dv
        i0 = np.floor(x).astype(np.int64)
        w = x - i0
        i0 = np.clip(i0, 0, nv - 2)
        score = (ccf[e_idx, i0] * (1 - w) + ccf[e_idx, i0 + 1] * w).sum(axis=2)         # (nK, nPhi)

        s1 += score.sum()
        s2 += np.square(score).sum()
        sample.append(score.ravel()[rng.integers(0, score.size, 400)])
        max_kp_P[:, ip] = score.max(axis=1)
        max_P_phi[ip] = score.max(axis=0)
        np.maximum(max_kp_phi, score, out=max_kp_phi)
        if keep_cube:
            cube[:, ip, :] = score
        if ip == ip_truth:
            slice_truth = score.astype(np.float32)
        j = np.unravel_index(np.argmax(score), score.shape)
        if score[j] > peak:
            peak, best = float(score[j]), (float(kp[j[0]]), float(Pi), float(phi0[j[1]]))
        if (ip + 1) % max(nP // 5, 1) == 0:
            log.info("  blind search %3.0f%%  (%.0fs)", 100 * (ip + 1) / nP, time.time() - t0)

    n = nK * nP * nPhi
    mean = s1 / n
    std = float(np.sqrt(max(s2 / n - mean**2, 0.0)))
    return SearchResult(kp, P, phi0, max_kp_P, max_kp_phi, max_P_phi, peak, best, float(mean), std,
                        float(np.median(np.concatenate(sample))), n, slice_truth, cube)


def standard_scan(ccf, v_grid, t, kp, P, phi0):
    """Known-ephemeris Kp - v_rest map built from the same per-epoch CCFs (the 'standard' method)."""
    out = np.zeros((len(kp), len(v_grid)))
    for ik, K in enumerate(kp):
        rv = rv_curve(t, K, P, phi0)
        for e in range(len(t)):
            out[ik] += np.interp(v_grid + rv[e], v_grid, ccf[e], left=0.0, right=0.0)
    return out


def rv_rms(t, par_a, par_b):
    """RMS velocity difference at the epochs between two (Kp, P, phi0) solutions.
    This, not (P, phi0) equality, is the right success criterion: with ~10 sparse epochs
    many (P, phi0) pairs give the same RV curve."""
    return float(np.sqrt(np.mean((rv_curve(t, *par_a) - rv_curve(t, *par_b)) ** 2)))


# =============================================================================
# One analysis (inject -> residuals -> CCF -> blind search)
# =============================================================================
def analyse(data, signal, cfg: Config, grids, tw, tsig, truth_P=None, keep_cube=False):
    resid, a, b = make_residuals(data, signal, cfg.analysis)
    ccf, nrm = per_epoch_ccf(data.wave, resid, tw, tsig, cfg.data.chips, grids.v)
    N_e = np.median(nrm, axis=1)
    res = blind_search(ccf, data.t, grids, truth_P=truth_P, keep_cube=keep_cube, seed=cfg.run.seed)
    res.norm_total = float(N_e.sum())
    return dict(resid=resid, ccf=ccf, N_e=N_e, search=res)


def _signal_stats(signal, chips):
    s = signal[:, chips, :]
    nz = s[np.isfinite(s) & (s != 0)]
    return dict(rms_all_pixels=float(np.sqrt(np.nanmean(s**2))),
                rms_nonzero=float(np.sqrt(np.mean(nz**2))) if nz.size else 0.0,
                max_abs=float(np.nanmax(np.abs(s))), frac_nonzero=float(nz.size / s.size))


# =============================================================================
# Full pipeline
# =============================================================================
def run_pipeline(cfg: Config, data: Dataset, tmpl, out_dir, truth: Optional[Truth] = None,
                 control: Optional[dict] = None, make_plots=True, grids: Optional[Grids] = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inj = cfg.injection
    truth = truth or nominal_truth(inj)
    grids = grids or build_grids(cfg.grid, cfg.analysis, data.t, truth)
    tw, tsig, eps = build_moon_signal(*tmpl, inj, cfg.template)
    if not (grids.kp[0] <= truth.Kp <= grids.kp[-1]):
        raise ValueError("injected Kp outside the search grid")

    if control is None and cfg.run.run_control:
        log.info("Noise-only control search")
        control = analyse(data, np.zeros_like(data.flux), cfg, grids, tw, tsig)

    log.info("Injection: Kp=%.2f km/s, P=%.3f d, phi0=%.3f, scale=%.3g", truth.Kp / 1e3,
             truth.P / DAY, truth.phi0, inj.scale)
    signal, rv_true = injection_signal(data.wave, data.t, tw, tsig, truth, inj.scale, inj.chips)
    run = analyse(data, signal, cfg, grids, tw, tsig, truth_P=truth.P, keep_cube=cfg.run.keep_cube)
    res = run["search"]

    n_tot = res.norm_total
    best = res.best
    score_true = truth_score(run["ccf"], grids.v, rv_true)
    ik = int(np.argmin(np.abs(grids.kp - truth.Kp)))
    std_map = standard_scan(run["ccf"], grids.v, data.t, grids.kp, truth.P, truth.phi0)
    off = np.abs(grids.v) > 20e3
    std_peak = float(std_map[ik, np.argmin(np.abs(grids.v))])
    std_z = (std_peak - std_map[:, off].mean()) / std_map[:, off].std()

    s = dict(
        truth=dict(Kp_kms=truth.Kp / 1e3, P_days=truth.P / DAY, phi0=truth.phi0, scale=inj.scale,
                   rv_kms=(rv_true / 1e3).tolist()),
        epochs=dict(dates=data.dates, t_days=(data.t / DAY).tolist()),
        signal=_signal_stats(signal, cfg.data.chips),
        grid=grids.report,
        blind=dict(best_Kp_kms=best[0] / 1e3, best_P_days=best[1] / DAY, best_phi0=best[2],
                   peak_score=res.peak, z_own_stats=res.z(res.peak),
                   analytic_snr_peak=res.peak / np.sqrt(n_tot),
                   analytic_snr_at_truth=score_true / np.sqrt(n_tot),
                   expected_snr_at_truth=inj.scale * np.sqrt(n_tot),
                   rv_rms_vs_truth_kms=rv_rms(data.t, best, (truth.Kp, truth.P, truth.phi0)) / 1e3),
        standard=dict(value_at_truth=std_peak, z_vs_offpeak=float(std_z),
                      analytic_snr_at_truth=std_peak / np.sqrt(n_tot)),
    )
    s["blind"]["recovered"] = bool(s["blind"]["rv_rms_vs_truth_kms"] * 1e3 < cfg.run.rv_tol)
    if control is not None:
        c = control["search"]
        s["control"] = dict(peak_score=c.peak, z_peak_own_stats=c.z(c.peak), best=c.best,
                            analytic_snr_peak=c.peak / np.sqrt(n_tot))
        s["blind"]["z_vs_control_stats"] = float(c.z(res.peak, c))
        s["blind"]["peak_exceeds_control_peak"] = bool(res.peak > c.peak)
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    log.info("Blind: best Kp=%.2f km/s P=%.3f d phi0=%.3f | RV rms vs truth %.2f km/s | recovered=%s",
             best[0] / 1e3, best[1] / DAY, best[2], s["blind"]["rv_rms_vs_truth_kms"], s["blind"]["recovered"])

    if make_plots:
        plot_all(out, cfg, data, truth, grids, run, control, std_map, tw, tsig, eps, rv_true)
    return s, run, control


# =============================================================================
# Injection-recovery scan
# =============================================================================
def run_scan(cfg: Config, data, tmpl, out_dir, scales, n_trials=3):
    """Trial 0 uses the nominal (P, phi0); further trials draw P (uniform in frequency) and phi0 at random."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.run.seed)
    grids = build_grids(cfg.grid, cfg.analysis, data.t)
    tw, tsig, _ = build_moon_signal(*tmpl, cfg.injection, cfg.template)
    control = analyse(data, np.zeros_like(data.flux), cfg, grids, tw, tsig)
    rows = []
    for scale in scales:
        for k in range(n_trials):
            c2 = Config(**{f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()})
            c2.injection = InjectionConfig(**asdict(cfg.injection))
            c2.injection.scale = float(scale)
            if k == 0:
                truth = nominal_truth(c2.injection)
            else:
                f = rng.uniform(1 / (cfg.grid.p_max_days * DAY), 1 / (cfg.grid.p_min_days * DAY))
                P = 1 / f
                _, Kp = moon_orbit(c2.injection.M_planet_mjup, P / DAY, c2.injection.inc_deg)
                truth = Truth(Kp, P, rng.uniform(0, 1), c2.injection.v_sys)
            s, _, _ = run_pipeline(c2, data, tmpl, out / f"scale{scale:g}_trial{k}", truth=truth,
                                   control=control, make_plots=False, grids=grids)
            rows.append(dict(scale=scale, trial=k, Kp_true=truth.Kp / 1e3, P_true=truth.P / DAY,
                             phi0_true=truth.phi0, **{k_: s["blind"][k_] for k_ in (
                                 "best_Kp_kms", "best_P_days", "best_phi0", "z_vs_control_stats",
                                 "analytic_snr_at_truth", "expected_snr_at_truth",
                                 "rv_rms_vs_truth_kms", "recovered", "peak_exceeds_control_peak")},
                             standard_z=s["standard"]["z_vs_offpeak"]))
    with open(out / "scan_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sc = sorted(set(r["scale"] for r in rows))
    frac = [np.mean([r["recovered"] and r["peak_exceeds_control_peak"] for r in rows if r["scale"] == s_])
            for s_ in sc]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sc, frac, "o-")
    ax.set_xlabel("injection scale"); ax.set_ylabel("recovery fraction (RV match and peak > control)")
    ax.set_ylim(-0.05, 1.05); fig.tight_layout(); fig.savefig(out / "scan_recovery.png", dpi=130); plt.close(fig)
    return rows


# =============================================================================
# Plots
# =============================================================================
def plot_all(out, cfg, data, truth, grids, run, control, std_map, tw, tsig, eps, rv_true):
    res = run["search"]
    kpk, Pd = grids.kp / 1e3, grids.P / DAY
    t_d = data.t / DAY
    tt = np.linspace(data.t.min(), data.t.max(), 2000)

    # 1 injection overview
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(tt / DAY, truth.rv(tt) / 1e3, "-", lw=0.8)
    ax[0].plot(t_d, rv_true / 1e3, "ro")
    ax[0].set_xlabel("time from mean epoch [d]"); ax[0].set_ylabel("moon RV [km/s]")
    lam0 = np.nanmedian(data.wave[cfg.data.chips[len(cfg.data.chips) // 2]])
    sel = (tw > lam0 - 3) & (tw < lam0 + 3)
    ax[1].plot(tw[sel], tsig[sel], lw=0.6)
    ax[1].set_xlabel("wavelength [nm]"); ax[1].set_ylabel("injected line contrast")
    fig.tight_layout(); fig.savefig(out / "01_injection.png", dpi=130); plt.close(fig)

    # 2 per-epoch CCFs
    fig, ax = plt.subplots(figsize=(8, 5))
    v = grids.v / 1e3
    ccf = run["ccf"] / np.sqrt(run["N_e"])[:, None]
    pcm = ax.pcolormesh(v, np.arange(len(t_d)), ccf, shading="auto", cmap="viridis")
    fig.colorbar(pcm, label="CCF / sqrt(N)  (white-noise SNR)")
    ax.plot(rv_true / 1e3, np.arange(len(t_d)), "wo", mfc="none", label="injected")
    ax.plot(rv_curve(data.t, *res.best) / 1e3, np.arange(len(t_d)), "rx", label="best fit")
    ax.set_yticks(np.arange(len(t_d))); ax.set_yticklabels([f"{x:.0f} d" for x in t_d])
    ax.set_xlabel("velocity lag [km/s]"); ax.set_ylabel("epoch"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out / "02_epoch_ccf.png", dpi=130); plt.close(fig)

    # 3 blind-search results
    ref = control["search"] if control is not None else res
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    z = res.z(res.max_kp_P, ref)
    pcm = ax[0, 0].pcolormesh(Pd, kpk, z, shading="auto", rasterized=True)
    fig.colorbar(pcm, ax=ax[0, 0], label="z"); ax[0, 0].set_xlabel("P [d]"); ax[0, 0].set_ylabel("Kp [km/s]")
    ax[0, 0].set_title("max over phi0")
    z = res.z(res.max_kp_phi, ref)
    pcm = ax[0, 1].pcolormesh(res.phi0, kpk, z, shading="auto", rasterized=True)
    fig.colorbar(pcm, ax=ax[0, 1], label="z"); ax[0, 1].set_xlabel("phi0"); ax[0, 1].set_ylabel("Kp [km/s]")
    ax[0, 1].set_title("max over P")
    z = res.z(res.max_P_phi, ref)
    pcm = ax[1, 0].pcolormesh(res.phi0, Pd, z, shading="auto", rasterized=True)
    fig.colorbar(pcm, ax=ax[1, 0], label="z"); ax[1, 0].set_xlabel("phi0"); ax[1, 0].set_ylabel("P [d]")
    ax[1, 0].set_title("max over Kp")
    for a_, (xv, yv) in zip(ax.ravel()[:3], [(truth.P / DAY, truth.Kp / 1e3), (truth.phi0, truth.Kp / 1e3),
                                             (truth.phi0, truth.P / DAY)]):
        a_.plot(xv, yv, "w+", ms=14, mew=1.5)
    ax[0, 0].plot(res.best[1] / DAY, res.best[0] / 1e3, "rx")
    ax[0, 1].plot(res.best[2], res.best[0] / 1e3, "rx")
    ax[1, 0].plot(res.best[2], res.best[1] / DAY, "rx")
    ax[1, 1].plot(tt / DAY, truth.rv(tt) / 1e3, "k-", lw=0.8, label="injected")
    ax[1, 1].plot(tt / DAY, rv_curve(tt, *res.best) / 1e3, "r--", lw=0.8, label="recovered")
    ax[1, 1].plot(t_d, rv_true / 1e3, "ko"); ax[1, 1].set_xlabel("time [d]"); ax[1, 1].set_ylabel("RV [km/s]")
    ax[1, 1].legend()
    fig.tight_layout(); fig.savefig(out / "03_blind_search.png", dpi=130); plt.close(fig)

    # 4 standard Kp-v map (known ephemeris)
    fig, ax = plt.subplots(figsize=(8, 5))
    pcm = ax.pcolormesh(grids.v / 1e3, kpk, std_map / np.sqrt(run["N_e"].sum()), shading="auto", cmap="viridis")
    fig.colorbar(pcm, label="stacked CCF / sqrt(N)")
    ax.plot(0, truth.Kp / 1e3, "w+", ms=14, mew=1.5)
    ax.set_xlim(-100, 100); ax.set_xlabel("rest-frame velocity [km/s]"); ax.set_ylabel("Kp [km/s]")
    ax.set_title("Standard Kp scan at the injected P, phi0")
    fig.tight_layout(); fig.savefig(out / "04_standard_kp_map.png", dpi=130); plt.close(fig)


# =============================================================================
# Synthetic dataset for self-tests
# =============================================================================
def make_synthetic(seed=0, n_chips=15, n_pix=2048, noise=0.15):
    rng = np.random.default_rng(seed)
    pix = np.arange(n_pix)
    starts = 1990.0 + 32.0 * np.arange(n_chips)
    wave = starts[:, None] + 30.0 * pix[None] / (n_pix - 1) + 0.15 * (pix[None] / n_pix) ** 2
    mjd_off = np.array([0, 5, 102, 86, 83, 134, 138, 142, 132, 155, 160], float)   # deliberately unsorted
    n_e = len(mjd_off)
    static = np.ones((n_chips, n_pix))
    for c in range(n_chips):
        for _ in range(60):
            static[c] -= rng.uniform(0.01, 0.05) * np.exp(-0.5 * ((pix - rng.uniform(0, n_pix)) / 3.0) ** 2)
    flux = np.empty((n_e, n_chips, n_pix)); err = np.empty_like(flux)
    for e in range(n_e):
        sig = noise * rng.uniform(0.8, 1.3)
        flux[e] = static * (1 + 0.01 * rng.standard_normal()) + sig * rng.standard_normal((n_chips, n_pix))
        flux[e, :, :15] = np.nan; flux[e, :, -15:] = np.nan
        err[e] = sig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        combined = np.nanmean(flux, axis=0)
    t = (mjd_off - mjd_off.mean()) * DAY
    order = np.argsort(t)
    data = Dataset(wave, flux[order], err[order], combined, t[order], [f"syn{i}" for i in order])

    step = 0.0012
    tw = np.arange(2040.0, 2500.0, step)
    spikes = np.zeros(tw.size)
    spikes[rng.integers(0, tw.size, 4000)] = rng.uniform(0.1, 1.0, 4000)
    tau = gaussian_filter1d(spikes, sigma=0.0098 / step) * (0.0098 / step) * np.sqrt(2 * np.pi)
    tf = np.pi * planck_lambda_cgs(tw, 1300.0) * 1e-7 * np.exp(-tau)
    return data, (tw, tf)


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config"); ap.add_argument("--out", default="injection_results")
    ap.add_argument("--dump-config"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scan", help="comma-separated injection scales, e.g. 0.5,1,2")
    ap.add_argument("--n-trials", type=int, default=3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.dump_config:
        Path(args.dump_config).write_text(json.dumps(asdict(Config()), indent=2))
        print(f"wrote {args.dump_config}")
        return
    cfg = load_config(args.config)
    if args.synthetic:
        data, tmpl = make_synthetic()
        cfg.grid.max_rv_err = 2e3
        cfg.grid.kp_step = 1e3
    else:
        data, tmpl = load_dataset(cfg.data), load_template(cfg.template)
    if args.scan:
        run_scan(cfg, data, tmpl, args.out, [float(x) for x in args.scan.split(",")], args.n_trials)
    else:
        s, _, _ = run_pipeline(cfg, data, tmpl, args.out)
        print(json.dumps({k: s[k] for k in ("blind", "standard", "control") if k in s}, indent=2, default=float))


if __name__ == "__main__":
    main()
