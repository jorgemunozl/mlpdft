"""Uncertainty metrics for force predictions (NumPy only).

Conventions for one evaluation set:

* ``err``   (n_atoms_total, 3): predicted minus reference force, eV/Å;
* ``sigma`` (n_atoms_total, 3): predicted standard deviation, eV/Å, >= 0;
  every metric that divides by sigma, or compares an error with a multiple of
  it, uses ``max(sigma, SIGMA_FLOOR)`` (see ``SIGMA_FLOOR``);
* ``frame`` (n_atoms_total,):  index of the frame each atom belongs to;
* ``block`` (n_frames,):       resampling block of each frame (a replica, or a
  time block of one trajectory) for the bootstrap.

Calibration is fitted on a separate calibration set and applied unchanged to
every test set: a global scale ``alpha`` minimising the Gaussian NLL, and a
split-conformal multiplier ``q`` for a target coverage. Frames, not force
components, are the exchangeable units, so conformal coverage is a
component-level approximation; the block bootstrap carries the dependence.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import erfinv
from scipy.stats import spearmanr

# Smallest sigma a metric divides by, eV/Å (ADR-0009, note 2026-12-19).
#
# The 2-member subsets of an ensemble have a few force components on which
# both members predict the same float32 number, so their sample standard
# deviation is exactly 0 and the NLL, err/sigma and the conformal score are
# undefined. The floor is set by the resolution of float32 forces. Two float32
# values that differ are at least one spacing apart, 2^(e - 23) for
# 2^e <= |F| < 2^(e + 1), and k members of which one sits one spacing u from
# the others have a sample standard deviation u / sqrt(k). For |F| >= 2^-5
# eV/Å (0.031) the spacing is at least 2^-28 eV/Å = 3.7e-9, so any spread
# that float32 resolves among up to 5 members is at least 1.7e-9 eV/Å. Below
# 1e-9 eV/Å a spread is therefore zero to float32 resolution (or comes from a
# component under 0.031 eV/Å, where it is a single rounding step). On run
# a1184679 (node L1000-s1) the smallest non-zero sigma of every arm, subset
# and set is 1.3e-9 eV/Å (2^-29 / sqrt(2): two members one spacing apart on a
# component of 0.016 to 0.031 eV/Å), so the floor changes only the sigmas
# that are exactly 0 there, and the typical member spread (1e-3 to 1e-2 eV/Å)
# is six or more orders of magnitude above it. The floor never touches a
# sigma above it, and NaN or inf passes through unchanged (rule 1 of ADR-0009
# still fails on it). ``n_floored`` counts the components it raises.
SIGMA_FLOOR = 1e-9


def floor_sigma(sigma: np.ndarray) -> np.ndarray:
    """``max(sigma, SIGMA_FLOOR)`` element-wise; NaN and inf pass through."""
    return np.maximum(sigma, SIGMA_FLOOR)  # np.maximum propagates NaN, np.fmax would hide it


def sigma_check(sigma: np.ndarray) -> dict:
    """What the floor does to one sigma array: components raised, non-finite ones, total.

    ``n_floored`` counts finite components below ``SIGMA_FLOOR`` (zeros
    included); ``n_nonfinite`` counts NaN and inf, which no floor hides
    (ADR-0009 rule 1: no sigma may be non-finite).
    """
    s = np.asarray(sigma, dtype=float)
    finite = np.isfinite(s)
    return {"floor": SIGMA_FLOOR, "n_floored": int(np.sum(finite & (s < SIGMA_FLOOR))),
            "n_zero": int(np.sum(s == 0)), "n_nonfinite": int(np.sum(~finite)), "n_components": int(s.size)}


def identical_members(members: np.ndarray) -> dict:
    """Pairs of ensemble members whose predictions agree on every component (ADR-0009 rule 1).

    ``members`` has shape (M, ...). Returns the index pairs that are identical
    everywhere and the largest fraction of identical components over all
    pairs, so a floor on sigma never hides two copies of one model.
    """
    m = np.asarray(members).reshape(len(members), -1)
    pairs, worst = [], 0.0
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            same = float(np.mean(m[i] == m[j])) if m.shape[1] else 1.0
            worst = max(worst, same)
            if same == 1.0:
                pairs.append([i, j])
    return {"identical_pairs": pairs, "max_identical_fraction": worst}


def per_atom(err: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-atom force-error norm and per-atom uncertainty norm."""
    return np.linalg.norm(err, axis=1), np.sqrt((sigma ** 2).sum(axis=1))


def per_frame(err: np.ndarray, sigma: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame force RMSE and per-frame RMS uncertainty."""
    n = int(frame.max()) + 1
    count = np.bincount(frame, minlength=n) * 3
    rmse = np.sqrt(np.bincount(frame, (err ** 2).sum(axis=1), minlength=n) / count)
    srms = np.sqrt(np.bincount(frame, (sigma ** 2).sum(axis=1), minlength=n) / count)
    return rmse, srms


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def gaussian_nll(err: np.ndarray, sigma: np.ndarray) -> float:
    """Mean Gaussian negative log-likelihood per force component (sigma floored)."""
    sigma = floor_sigma(sigma)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + 0.5 * (err / sigma) ** 2))


def nll_scale(err: np.ndarray, sigma: np.ndarray) -> float:
    """Global factor alpha minimising the NLL of err under N(0, (alpha sigma)^2) (sigma floored)."""
    sigma = floor_sigma(sigma)
    return float(np.sqrt(np.mean((err / sigma) ** 2)))


def coverage(err: np.ndarray, sigma: np.ndarray, k: float) -> float:
    """Fraction of components with |err| <= k sigma (sigma floored)."""
    return float(np.mean(np.abs(err) <= k * floor_sigma(sigma)))


def miscalibration_area(err: np.ndarray, sigma: np.ndarray, n_levels: int = 99) -> float:
    """Mean |observed - nominal| coverage of central Gaussian intervals over levels in (0, 1) (sigma floored)."""
    levels = np.linspace(0.01, 0.99, n_levels)
    z = np.sqrt(2) * erfinv(levels)
    ratio = np.sort(np.abs(err / floor_sigma(sigma)).ravel())
    observed = np.searchsorted(ratio, z, side="right") / len(ratio)
    return float(np.mean(np.abs(observed - levels)))


def conformal_multiplier(err_cal: np.ndarray, sigma_cal: np.ndarray, target: float = 0.9) -> float:
    """Split-conformal quantile of |err|/sigma on the calibration set (sigma floored)."""
    scores = np.sort(np.abs(err_cal / floor_sigma(sigma_cal)).ravel())
    n = len(scores)
    rank = min(n - 1, int(np.ceil((n + 1) * target)) - 1)
    return float(scores[rank])


def auroc(score_in: np.ndarray, score_out: np.ndarray) -> float:
    """P(score_out > score_in) with ties counted as 1/2 (Mann-Whitney)."""
    scores = np.concatenate([score_in, score_out])
    ranks = np.empty(len(scores))
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks over ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n_in, n_out = len(score_in), len(score_out)
    u = ranks[n_in:].sum() - n_out * (n_out + 1) / 2
    return float(u / (n_in * n_out))


def block_bootstrap(stat: Callable[[np.ndarray], float], block: np.ndarray, n_boot: int = 1000,
                    seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of ``stat(frame_indices)`` resampling whole blocks with replacement."""
    rng = np.random.default_rng(seed)
    labels = np.unique(block)
    members = {b: np.flatnonzero(block == b) for b in labels}
    values = []
    for _ in range(n_boot):
        pick = rng.choice(labels, size=len(labels), replace=True)
        values.append(stat(np.concatenate([members[b] for b in pick])))
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    tail = 100 * (1 - level) / 2
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def _atoms_of(frame: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Atom indices of the chosen frames and their frame numbers 0..len(frames)-1 (repeats allowed)."""
    starts = np.searchsorted(frame, np.arange(frame.max() + 2))
    pieces = [np.arange(starts[f], starts[f + 1]) for f in frames]
    idx = np.concatenate(pieces)
    new_frame = np.repeat(np.arange(len(frames)), [len(p) for p in pieces])
    return idx, new_frame


def _select(err: np.ndarray, sigma: np.ndarray, frame: np.ndarray, frames: np.ndarray):
    """Atoms of the chosen frames, with frames renumbered 0..len(frames)-1 (repeats allowed)."""
    idx, new_frame = _atoms_of(frame, frames)
    return err[idx], sigma[idx], new_frame


def set_metrics(e: np.ndarray, s: np.ndarray, fr: np.ndarray, alpha: float | None = None,
                conformal_q: float | None = None, target: float = 0.9) -> dict:
    """Point metrics of one set: accuracy, ranking, raw and (given alpha, q) calibrated calibration."""
    ae, an = per_atom(e, s)
    fe, fs = per_frame(e, s, fr)
    row = {"force_rmse": float(np.sqrt(np.mean(e ** 2))), "force_mae": float(np.mean(np.abs(e))),
           "spearman_atom": spearman(ae, an), "spearman_frame": spearman(fe, fs),
           "nll_raw": gaussian_nll(e, s), "miscal_area_raw": miscalibration_area(e, s),
           "coverage_1sigma_raw": coverage(e, s, 1.0), "coverage_2sigma_raw": coverage(e, s, 2.0)}
    if alpha is not None:
        row.update({"nll_cal": gaussian_nll(e, alpha * s), "miscal_area_cal": miscalibration_area(e, alpha * s),
                    "coverage_1sigma_cal": coverage(e, alpha * s, 1.0),
                    "coverage_2sigma_cal": coverage(e, alpha * s, 2.0)})
    if conformal_q is not None:
        row[f"conformal_coverage_{int(round(100 * target))}"] = coverage(e, s, conformal_q)
    return row


def bootstrap_frames(block: np.ndarray, n_boot: int, seed: int = 0):
    """The frame indices of each block-bootstrap draw (whole blocks with replacement).

    ``summarize`` and ``summarize_subsets`` draw from this same sequence, so for
    one set and ``n_boot`` every arm, variant and member subset sees the same draws.
    """
    rng = np.random.default_rng(seed)
    labels = np.unique(block)
    members = {b: np.flatnonzero(block == b) for b in labels}
    for _ in range(n_boot):
        pick = rng.choice(labels, size=len(labels), replace=True)
        yield np.concatenate([members[b] for b in pick])


def _percentile_intervals(samples: dict[str, list[float]]) -> dict[str, list[float]]:
    out = {}
    for k, values in samples.items():
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        out[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2
    return out


def summarize(err: np.ndarray, sigma: np.ndarray, frame: np.ndarray, block: np.ndarray, *,
              alpha: float | None = None, conformal_q: float | None = None, target: float = 0.9,
              n_boot: int = 1000) -> dict:
    """Accuracy, ranking and calibration of one set, with block-bootstrap intervals.

    ``frame`` must be sorted (atoms grouped by frame), as produced by the evaluator.
    """
    if np.any(np.diff(frame) < 0):
        raise ValueError("atoms must be grouped by frame in increasing order")
    out: dict = {"n_frames": int(frame.max()) + 1, "n_atoms": int(len(frame)),
                 "n_blocks": int(len(np.unique(block)))}
    out["point"] = set_metrics(err, sigma, frame, alpha, conformal_q, target)
    keys = list(out["point"])
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for frames in bootstrap_frames(block, n_boot):
        resampled = set_metrics(*_select(err, sigma, frame, frames), alpha, conformal_q, target)
        for k in keys:
            samples[k].append(resampled[k])
    out["ci95"] = _percentile_intervals(samples)
    return out


def summarize_subsets(errs: list[np.ndarray], sigmas: list[np.ndarray], frame: np.ndarray,
                      block: np.ndarray, *, alphas: list[float | None] | None = None,
                      conformal_qs: list[float | None] | None = None, target: float = 0.9,
                      n_boot: int = 1000) -> dict:
    """``summarize`` of several (err, sigma) pairs of one set, averaged over the pairs.

    Each pair is one member subset of an ensemble, scored with its own
    calibration constants (``alphas[i]``, ``conformal_qs[i]``). The point
    estimate of a metric is its mean over the subsets; for the interval, every
    bootstrap draw (the draws of ``summarize``, shared by all subsets) averages
    the metric over the subsets, and the percentiles are taken of those
    averages, so the interval is that of the subset-averaged quantity. A metric
    undefined (NaN) for one subset is undefined for the average. With a single
    pair this equals ``summarize``. ``subset_points`` keeps each subset's point
    metrics.
    """
    if np.any(np.diff(frame) < 0):
        raise ValueError("atoms must be grouped by frame in increasing order")
    if len(errs) != len(sigmas) or not errs:
        raise ValueError("need one sigma per err, and at least one subset")
    n = len(errs)
    alphas = list(alphas) if alphas is not None else [None] * n
    qs = list(conformal_qs) if conformal_qs is not None else [None] * n
    if len(alphas) != n or len(qs) != n:
        raise ValueError("need one alpha and one conformal q per subset")
    out: dict = {"n_frames": int(frame.max()) + 1, "n_atoms": int(len(frame)),
                 "n_blocks": int(len(np.unique(block))), "n_subsets": n}
    points = [set_metrics(e, s, frame, a, q, target) for e, s, a, q in zip(errs, sigmas, alphas, qs)]
    keys = list(points[0])
    if any(list(p) != keys for p in points):
        raise ValueError("subsets must all be calibrated, or all not")
    out["point"] = {k: float(np.mean([p[k] for p in points])) for k in keys}
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for frames in bootstrap_frames(block, n_boot):
        idx, new_frame = _atoms_of(frame, frames)  # one selection, shared by every subset
        draws = [set_metrics(e[idx], s[idx], new_frame, a, q, target)
                 for e, s, a, q in zip(errs, sigmas, alphas, qs)]
        for k in keys:
            samples[k].append(float(np.mean([d[k] for d in draws])))
    out["ci95"] = _percentile_intervals(samples)
    out["subset_points"] = points
    return out


def shift_auroc(sigma_in: np.ndarray, frame_in: np.ndarray, sigma_out: np.ndarray, frame_out: np.ndarray) -> float:
    """AUROC of the per-frame RMS uncertainty for separating a shifted set from the in-distribution set."""
    _, s_in = per_frame(np.zeros_like(sigma_in), sigma_in, frame_in)
    _, s_out = per_frame(np.zeros_like(sigma_out), sigma_out, frame_out)
    return auroc(s_in, s_out)


def ensemble_diversity(member_err: np.ndarray) -> dict:
    """How different the members of an ensemble are, from their force errors.

    ``member_err`` has shape (members, n_atoms_total, 3): each member's
    predicted minus reference force. The squared spread (population variance
    across members) obeys mean member MSE = ensemble MSE + mean squared spread
    (the ambiguity decomposition), so ``spread_fraction`` is the share of the
    members' error that averaging removes. ``error_to_spread`` uses the sample
    standard deviation (ddof = 1), the sigma the evaluator reports. See
    ``assets/research/methods/ensemble-diversity.md`` for how to read them.
    """
    e = np.asarray(member_err, dtype=float).reshape(len(member_err), -1)
    k = e.shape[0]
    if k < 2:
        raise ValueError("diversity needs at least two members")
    member_mse = np.mean(e ** 2, axis=1)
    mean_err = e.mean(axis=0)
    ensemble_mse = float(np.mean(mean_err ** 2))
    spread_sq = float(np.mean(e.var(axis=0)))
    sigma_rms = float(np.sqrt(np.mean(e.var(axis=0, ddof=1))))
    corr = np.corrcoef(e)
    pairs = corr[np.triu_indices(k, 1)]
    member_rmse = np.sqrt(member_mse)
    ensemble_rmse = float(np.sqrt(ensemble_mse))
    return {
        "members": int(k),
        "member_rmse": [float(v) for v in member_rmse],
        "ensemble_rmse": ensemble_rmse,
        "best_member_rmse": float(member_rmse.min()),
        "mean_gain": ensemble_rmse / float(member_rmse.min()),
        "spread_fraction": spread_sq / float(member_mse.mean()),
        "error_correlation": float(np.mean(pairs)),
        # identical members leave only rounding noise in the spread
        "error_to_spread": (ensemble_rmse / sigma_rms if sigma_rms > 1e-12 * ensemble_rmse
                            else float("inf")),
    }


def shift_growth(err: np.ndarray, sigma: np.ndarray, err_id: np.ndarray, sigma_id: np.ndarray) -> dict:
    """Growth of the RMS uncertainty and of the RMS error from the in-distribution set to a shifted set.

    ``common_mode_index`` = sigma growth / error growth. Below 1, the
    uncertainty grows more slowly than the error along this shift, which is what
    an error shared by every member (or invisible to a frozen body) produces.
    """
    sigma_growth = float(np.sqrt(np.mean(sigma ** 2)) / np.sqrt(np.mean(sigma_id ** 2)))
    error_growth = float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(err_id ** 2)))
    return {"sigma_growth": sigma_growth, "error_growth": error_growth,
            "common_mode_index": sigma_growth / error_growth}


RISK_COVERAGE_FRACTIONS = (0.5, 0.8, 0.9, 1.0)


def risk_coverage(err: np.ndarray, sigma: np.ndarray, frame: np.ndarray,
                  fractions: tuple[float, ...] = RISK_COVERAGE_FRACTIONS) -> dict:
    """Force RMSE of the frames kept when the most uncertain ones are rejected.

    For each fraction f, keep the ceil(f n) frames with the lowest per-frame RMS
    sigma and return the force RMSE over all their components: the root of the
    atom-weighted mean square, not the mean of per-frame RMSEs (2026-11-25
    review, finding 13). ``oracle_rmse`` keeps the frames with the lowest error
    instead, the best any ranking can do when frames have equal atom counts (as
    in every design-C set, each one trajectory or replicas of one cell);
    ``random_rmse`` is the RMSE of all
    frames, what a ranking without information achieves on average.
    """
    sq = np.bincount(frame, (err ** 2).sum(axis=1))
    count = np.bincount(frame) * 3
    fe, fs = per_frame(err, sigma, frame)

    def kept_rmse(order: np.ndarray, f: float) -> float:
        keep = order[: max(1, int(np.ceil(f * len(order))))]
        return float(np.sqrt(sq[keep].sum() / count[keep].sum()))

    by_sigma = np.argsort(fs, kind="stable")
    by_error = np.argsort(fe, kind="stable")
    return {"fractions": [float(f) for f in fractions],
            "rmse": [kept_rmse(by_sigma, f) for f in fractions],
            "oracle_rmse": [kept_rmse(by_error, f) for f in fractions],
            "random_rmse": float(np.sqrt(sq.sum() / count.sum()))}


def block_rmse(err: np.ndarray, frame: np.ndarray, block: np.ndarray) -> dict:
    """Force RMSE of each block of frames, in block order, and the last-over-first ratio.

    On a single trajectory split into time blocks this is the leakage trend of
    the 2026-11-25 review (finding 3): a fine-tuned model whose error rises
    along the blocks while the zero-shot model stays flat is drawing on
    correlation with the training trajectory.
    """
    sq = np.bincount(frame, (err ** 2).sum(axis=1))
    count = np.bincount(frame) * 3
    labels = np.unique(block)
    rmse = [float(np.sqrt(sq[block == b].sum() / count[block == b].sum())) for b in labels]
    return {"blocks": [int(b) for b in labels], "rmse": rmse,
            "last_over_first": rmse[-1] / rmse[0] if rmse[0] > 0 else float("nan")}


def energy_summary(err: np.ndarray, sigma: np.ndarray | None = None) -> dict:
    """Energy accuracy (and ranking, given a sigma) of one set; per-atom energies in eV/atom.

    ``err`` is the predicted minus reference energy of each frame divided by
    its atom count; ``sigma`` the matching per-atom energy uncertainty.

    * ``energy_bias``: the mean error. It holds the difference of energy
      references (the zero-shot model's isolated-atom energies are not those of
      the QE pseudopotentials, and LiF-only training cannot separate the Li and
      F references), so it is reported but not compared between sets.
    * ``energy_rmse``: raw RMSE, bias included.
    * ``energy_rmse_centred``: the RMSE after removing the set's mean error,
      i.e. the spread of the error within the set. One constant is fitted per
      set and arm, the same way for every arm, so it does not favour one arm
      (finding 14 was about offsets fitted for the zero-shot model only).
    * ``energy_spearman``: Spearman rho between the per-frame |centred error|
      and sigma, when a sigma is given.
    """
    e = np.asarray(err, dtype=float)
    centred = e - e.mean()
    out = {"n_frames": int(len(e)), "energy_bias": float(e.mean()),
           "energy_rmse": float(np.sqrt(np.mean(e ** 2))),
           "energy_rmse_centred": float(np.sqrt(np.mean(centred ** 2)))}
    if sigma is not None:
        s = np.asarray(sigma, dtype=float)
        out["energy_rms_sigma"] = float(np.sqrt(np.mean(s ** 2)))
        out["energy_spearman"] = spearman(np.abs(centred), s)
    return out


def integrated_time(x: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time of an evenly spaced series, in samples.

    tau_int(W) = 1/2 + sum_{k=1..W} rho(k), at Sokal's automatic window: the
    smallest W >= c tau_int(W). rho is the normalised autocovariance with the
    1/N estimator, whose sum over every lag is -1/2, so a window always exists
    below N. NaN for a constant series. White noise gives 1/2.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean() if n else x
    if n < 2 or np.ptp(x) == 0:
        return float("nan")
    length = 1 << (2 * n - 1).bit_length()  # zero padding: no circular wrap
    fft = np.fft.rfft(x, n=length)
    acov = np.fft.irfft(fft * fft.conj(), n=length)[:n]
    tau = 0.5 + np.cumsum(acov[1:] / acov[0])  # tau[i] is tau_int(W = i + 1)
    inside = np.arange(1, n) >= c * tau
    return float(tau[np.argmax(inside)] if inside.any() else tau[-1])


def effective_frames(x: np.ndarray) -> float:
    """Effective number of independent samples, N / (2 tau_int), limited to [1, N].

    An upper bound for a series that drifts or is dominated by one oscillation
    (``assets/research/methods/autocorrelation.md``).
    """
    tau = integrated_time(x)
    n = len(x)
    if np.isnan(tau):
        return float("nan")
    return float(n if tau <= 0.5 else max(1.0, n / (2 * tau)))


def error_spread(frame_rmse: np.ndarray) -> dict:
    """Relative spread of the per-frame force RMSE: what a ranking of the frames has to work with.

    ``err_cv`` is the sample standard deviation over the mean, ``err_iqr_ratio``
    the interquartile range over the median.
    """
    x = np.asarray(frame_rmse, dtype=float)
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return {"err_cv": float(x.std(ddof=1) / x.mean()) if len(x) > 1 else float("nan"),
            "err_iqr_ratio": float((q3 - q1) / q2)}
