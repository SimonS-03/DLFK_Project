"""Feature-suppression scores for one matched grayscale image pair.

LV and HFE follow Appendix A's non-overlapping windows, strict frequency
cutoff, and capped ratios. The combined scores use Appendix A's arithmetic
means. GC follows the released ablation script's NumPy finite differences.
ESSIM uses Appendix A's Sobel magnitudes with the shared SSIM range described
in edge_ssim. Clipping the Shape components is a project convention.
"""

import math
from numbers import Integral, Real

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def _validate_pair(
    original: np.ndarray, suppressed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    for name, image in (("original", original), ("suppressed", suppressed)):
        if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
            raise ValueError(f"{name} must be a nonempty 2D grayscale NumPy array")
        if image.dtype.type not in (np.float32, np.float64):
            raise ValueError(f"{name} must have dtype float32 or float64")
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"{name} must contain finite values in [0, 1]")
    if original.shape != suppressed.shape:
        raise ValueError("original and suppressed must have the same shape")
    return (
        original.astype(np.float64, copy=False),
        suppressed.astype(np.float64, copy=False),
    )


def _capped_ratio(original: float, suppressed: float) -> float:
    if original == 0:
        return math.nan
    return float(np.minimum(suppressed / original, 1.0))


def local_variance(
    original: np.ndarray, suppressed: np.ndarray, *, window_size: int = 11
) -> float:
    """Return the capped ratio of mean population variances over full windows."""
    original, suppressed = _validate_pair(original, suppressed)
    if (
        isinstance(window_size, bool)
        or not isinstance(window_size, Integral)
        or window_size < 1
    ):
        raise ValueError("window_size must be a positive integer")
    rows, cols = (length // window_size for length in original.shape)
    if rows == 0 or cols == 0:
        raise ValueError(
            f"image shape {original.shape} is too small for LV window_size={window_size}"
        )

    def mean_variance(image: np.ndarray) -> float:
        cropped = image[:rows * window_size, :cols * window_size]
        windows = cropped.reshape(rows, window_size, cols, window_size)
        # Use a window pixel as the origin so constant windows have exact zero variance.
        offsets = windows - windows[:, :1, :, :1]
        return float(offsets.var(axis=(1, 3)).mean())

    return _capped_ratio(mean_variance(original), mean_variance(suppressed))


def high_frequency_energy(
    original: np.ndarray, suppressed: np.ndarray, *, radius: float = 11
) -> float:
    """Return the capped ratio of power fractions strictly outside radius in FFT bins."""
    original, suppressed = _validate_pair(original, suppressed)
    if (
        isinstance(radius, bool)
        or not isinstance(radius, Real)
        or not math.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("radius must be a finite nonnegative number")

    height, width = original.shape
    y = np.arange(height) - height // 2
    x = np.arange(width) - width // 2
    outside = np.hypot(y[:, None], x) > radius

    def power_fraction(image: np.ndarray) -> float:
        # A constant image has only DC power, even when the FFT has roundoff.
        peak = image.max()
        if peak == 0:
            return math.nan
        if image.min() == peak:
            return 0.0
        # A common factor across bins cancels in the fraction. Scaling by the
        # peak keeps the squared magnitudes representable for very dim images.
        power = np.abs(np.fft.fftshift(np.fft.fft2(image / peak))) ** 2
        return float(power[outside].sum() / power.sum())

    return _capped_ratio(power_fraction(original), power_fraction(suppressed))


def edge_ssim(
    original: np.ndarray,
    suppressed: np.ndarray,
    *,
    sobel_kernel_size: int = 11,
    ssim_window_size: int = 7,
    data_range: float | None = None,
) -> float:
    """Return raw SSIM between signed Sobel derivatives' magnitude maps.

    Sobel uses OpenCV's default reflected border. SSIM uses scikit-image's
    uniform windows and sample covariance. By project convention the maps
    share a data range from zero to the larger of their two maxima unless
    data_range is supplied. Two identically zero maps score 1.
    """
    original, suppressed = _validate_pair(original, suppressed)
    if (
        isinstance(sobel_kernel_size, bool)
        or not isinstance(sobel_kernel_size, Integral)
        or not 1 <= sobel_kernel_size <= 31
        or sobel_kernel_size % 2 == 0
    ):
        raise ValueError("sobel_kernel_size must be an odd integer between 1 and 31")
    if (
        not isinstance(ssim_window_size, Integral)
        or ssim_window_size < 3
        or ssim_window_size % 2 == 0
    ):
        raise ValueError("ssim_window_size must be an odd integer of at least 3")
    if min(original.shape) < ssim_window_size:
        raise ValueError(
            f"image shape {original.shape} is too small for ssim_window_size={ssim_window_size}"
        )
    if data_range is not None and (
        isinstance(data_range, bool)
        or not isinstance(data_range, Real)
        or not math.isfinite(data_range)
        or data_range <= 0
    ):
        raise ValueError("data_range must be a finite positive number")

    def sobel_magnitude(image: np.ndarray) -> np.ndarray:
        if image.min() == image.max():
            return np.zeros_like(image)
        kernel_size = int(sobel_kernel_size)
        gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=kernel_size)
        gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=kernel_size)
        return np.hypot(gx, gy)

    original_edges = sobel_magnitude(original)
    suppressed_edges = sobel_magnitude(suppressed)
    peak = float(max(original_edges.max(), suppressed_edges.max()))
    if peak == 0:
        return 1.0
    score = structural_similarity(
        original_edges,
        suppressed_edges,
        win_size=int(ssim_window_size),
        data_range=peak if data_range is None else float(data_range),
    )
    return float(score)


def gradient_correlation(original: np.ndarray, suppressed: np.ndarray) -> float:
    """Average the Pearson correlations of matching signed gradient components."""
    original, suppressed = _validate_pair(original, suppressed)
    if min(original.shape) < 2:
        raise ValueError("gradient_correlation needs at least two pixels along each axis")

    correlations = []
    for original_axis, suppressed_axis in zip(np.gradient(original), np.gradient(suppressed)):
        if np.ptp(original_axis) == 0 or np.ptp(suppressed_axis) == 0:
            return math.nan
        correlations.append(np.corrcoef(original_axis.ravel(), suppressed_axis.ravel())[0, 1])
    return float(np.mean(correlations))


def compute_suppression_metrics(
    original: np.ndarray,
    suppressed: np.ndarray,
    *,
    lv_window_size: int = 11,
    radius: float = 11,
    sobel_kernel_size: int = 11,
    ssim_window_size: int = 7,
    data_range: float | None = None,
) -> dict[str, float]:
    """Return LV, HFE, raw ESSIM and GC, Texture, and Shape for one pair.

    Texture averages LV and HFE. As a project convention, Shape clips ESSIM
    and GC individually to [0, 1] before averaging. A NaN component makes its
    combined score NaN.
    """
    lv = local_variance(original, suppressed, window_size=lv_window_size)
    hfe = high_frequency_energy(original, suppressed, radius=radius)
    essim = edge_ssim(
        original,
        suppressed,
        sobel_kernel_size=sobel_kernel_size,
        ssim_window_size=ssim_window_size,
        data_range=data_range,
    )
    gc = gradient_correlation(original, suppressed)
    return {
        "LV": lv,
        "HFE": hfe,
        "ESSIM": essim,
        "GC": gc,
        "Texture": (lv + hfe) / 2,
        "Shape": float((np.clip(essim, 0, 1) + np.clip(gc, 0, 1)) / 2),
    }
