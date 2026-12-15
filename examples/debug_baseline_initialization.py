"""
Debug `Model.auto_initialize_baseline_states`: find the cases where its slope is far off, and
compare it before and after the fix of `DataProcess.decompose_data`.

Each case is generated with Canari from a known level and slope, then initialized from windows of
different lengths. The slope error is |estimated - true| * window length / std(data), i.e. how far
the baseline drifts from the true one over the window. Above MAX_ERROR, the estimate fails.

A reference slope (one least-squares fit of a line plus sines at the true periods) gets the same
check. Where it fails too, the window is ambiguous and the function is not to blame.

Run from the root of the repository: python examples/debug_baseline_initialization.py
"""

from typing import Tuple
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from canari import DataProcess, Model
from canari.component import Autoregression, LocalTrend, Periodic, WhiteNoise

LEVEL = 5.0
SLOPE = 0.02
WINDOWS = [24, 60, 120, 480]  # 1, 2.5, 5 and 20 cycles of the main period
NUM_SERIES = 20  # random series per case
MAX_ERROR = 0.5

# Components
noise = WhiteNoise(std_error=0.1)
ar_low_phi = Autoregression(phi=0.3, std_error=0.3)
ar_high_phi = Autoregression(phi=0.99, std_error=0.05)
simple = [Periodic(period=24, mu_states=[1, 0])]
multiple = simple + [
    Periodic(period=12, mu_states=[0, 0.6]),
    Periodic(period=168, mu_states=[0.8, 0]),
]


# Missing data: which of the n time steps to hide
def missing_random(n):
    return np.random.rand(n) < 0.2


def missing_block(n):
    return slice(n // 3, n // 3 + n // 4)


def missing_start(n):
    return slice(0, n // 4)


# name: (true slope, components added to the baseline, missing data)
CASES = {
    "No periodicity": (SLOPE, [noise], None),
    "Simple periodic": (SLOPE, simple + [noise], None),
    "Simple periodic, no trend": (0.0, simple + [noise], None),
    "Complex periodic": (SLOPE, multiple + [noise], None),
    "Missing at random": (SLOPE, simple + [noise], missing_random),
    "Missing block": (SLOPE, simple + [noise], missing_block),
    "Missing start": (SLOPE, simple + [noise], missing_start),
    "AR, phi=0.3": (SLOPE, simple + [ar_low_phi], None),
    "AR, phi=0.99": (SLOPE, simple + [ar_high_phi], None),
    "Complex + AR 0.99 + missing": (SLOPE, multiple + [ar_high_phi], missing_random),
}

# Cases to plot; the printed table has all of them
PLOTTED_CASES = [
    "Missing block",
    "Missing start",
    "AR, phi=0.3",
    "AR, phi=0.99",
    "Complex + AR 0.99 + missing",
]


def generate_data(slope, components):
    """Generate NUM_SERIES series whose baseline is LEVEL + slope * t."""
    model = Model(LocalTrend(mu_states=[LEVEL - slope, slope]), *components)
    return model.generate_time_series(NUM_SERIES, max(WINDOWS))[0]


# Copy of `DataProcess.decompose_data` before the fix (commit e53a91d), only renamed
def decompose_data_before(data) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Decompose a time series into a linear trend, seasonality, and residual following:

     - Use a Fourier transform to estimate seasonality.
     - `Deseasonalized_data = data - seasonality`
     - Estimate a linear trend by fitting `Deseasonalized_data` with a first order polynomial
     - Estimate residual = data - trend - seasonality

    Args:
        data (np.ndarray): 1D array.

    Returns:
        tuple: (trend, slope_of_trend, seasonality, residual)


    Examples:
        >>> train_set, val_set, test_set, all_data = dp.get_splits()
        >>> trend, slope_of_trend, seasonality, residual = DataProcess.decompose_data(train_set["y"].flatten())
    """

    def handle_missing_data(data):
        if np.isnan(data).any():
            data = (
                pd.Series(data)
                .interpolate(method="linear", limit_direction="both")
                .to_numpy()
            )
        return data

    def estimate_window(data):
        fft_spectrum = np.fft.fft(data - np.mean(data))
        frequencies = np.fft.fftfreq(len(data))
        power = np.abs(fft_spectrum)
        peak_frequency = frequencies[np.argmax(power[1:]) + 1]
        period = int(1 / peak_frequency) if peak_frequency > 0 else len(data) // 10
        return max(3, period)

    def estimate_seasonality(data, window):
        period = window
        seasonality = np.zeros_like(data)
        for i in range(period):
            seasonality[i::period] = np.mean(data[i::period])
        return seasonality - np.mean(seasonality)

    def estimate_trend(deseasonalized_data):
        x = np.arange(len(deseasonalized_data))
        slope, intercept = np.polyfit(x, deseasonalized_data, 1)
        return slope * x + intercept, slope

    data = handle_missing_data(np.array(data))
    window = estimate_window(data)
    seasonality = estimate_seasonality(data, window)
    deseasonalized_data = data - seasonality
    trend, slope = estimate_trend(deseasonalized_data)
    residual = data - trend - seasonality
    return trend, slope, seasonality, residual


def auto_baseline(data):
    """Level and slope given by the function under test."""
    model = Model(LocalTrend(), WhiteNoise())
    model.auto_initialize_baseline_states(data)
    slope = model.mu_states[model.get_states_index("trend")]
    return np.array([model._mu_local_level, slope.item()])


def reference_slope(data, components):
    """Slope of a line fitted together with the true periods, ignoring missing data."""
    t = np.arange(len(data))
    columns = [t, np.ones(len(t))]
    for component in components:
        if isinstance(component, Periodic) and component.period <= len(t):
            angle = 2 * np.pi * t / component.period
            columns += [np.cos(angle), np.sin(angle)]
    observed = ~np.isnan(data)
    X = np.column_stack(columns)
    return np.linalg.lstsq(X[observed], data[observed], rcond=None)[0][0]


def failure_rate(slopes, true_slope, data):
    """Share of series whose slope error is above MAX_ERROR, and the errors."""
    error = np.abs(slopes - true_slope) * data.shape[1] / np.nanstd(data, axis=1)
    return np.mean(error > MAX_ERROR), error


def plot_fit(ax, data, true_slope, before, after):
    """Plot the data with the true baseline and the ones estimated before and after the fix."""
    t = np.arange(len(data))
    ax.plot(t, data, ".-", color="#b3b3b3", lw=0.8, ms=2.5, label="data")
    ax.plot(t, before[0] + before[1] * t, color="#257de0", lw=2, label="before the fix")
    ax.plot(t, after[0] + after[1] * t, color="#f47230", lw=2, label="after the fix")
    ax.plot(t, LEVEL + true_slope * t, "--", color="#191919", lw=1.2, label="true baseline")


def main():
    np.random.seed(0)
    results = []
    fig, axes = plt.subplots(
        len(PLOTTED_CASES), len(WINDOWS), figsize=(16, 9), layout="constrained", squeeze=False
    )
    rows = dict(zip(PLOTTED_CASES, axes))

    for name, (true_slope, components, missing) in CASES.items():
        series = generate_data(true_slope, components)

        for column, n in enumerate(WINDOWS):
            data = series[:, :n].copy()
            if missing:
                for y in data:
                    y[missing(n)] = np.nan

            after = np.array([auto_baseline(y) for y in data])
            with patch.object(DataProcess, "decompose_data", decompose_data_before):
                before = np.array([auto_baseline(y) for y in data])
            reference = np.array([reference_slope(y, components) for y in data])

            fails_before, error_before = failure_rate(before[:, 1], true_slope, data)
            fails_after, _ = failure_rate(after[:, 1], true_slope, data)
            fails_reference, _ = failure_rate(reference, true_slope, data)
            results.append(
                {
                    "case": name,
                    "window": n,
                    "true slope": true_slope,
                    "slope before": np.median(before[:, 1]),
                    "slope after": np.median(after[:, 1]),
                    "fails before": f"{fails_before:.0%}",
                    "fails after": f"{fails_after:.0%}",
                    "fails reference": f"{fails_reference:.0%}",
                }
            )

            if name not in rows:
                continue

            # Plot the series with the median error before the fix
            ax = rows[name][column]
            i = np.argsort(error_before)[NUM_SERIES // 2]
            plot_fit(ax, data[i], true_slope, before[i], after[i])
            ax.set_title(
                f"slope {before[i, 1]:.3f} -> {after[i, 1]:.3f} (true {true_slope}), "
                f"fails {fails_before:.0%} -> {fails_after:.0%}",
                fontsize=9,
            )

    print(pd.DataFrame(results).round(3).to_string(index=False))
    for name, row in rows.items():
        row[0].set_ylabel(name.replace(", ", ",\n").replace(" + ", "\n+ "))
    fig.supxlabel("time step")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    plt.show()


if __name__ == "__main__":
    main()
