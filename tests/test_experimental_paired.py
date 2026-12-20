from datetime import date

import numpy as np
import pytest

from joseph_mini.experimental.paired import label_overlap_summary, paired_loss_comparison


@pytest.mark.parametrize("lag", [0, 1, 4, 5])
def test_paired_mean_matches_full_bartlett_covariance_matrix(lag):
    result = paired_loss_comparison([4, 3, 5, 2, 1, 3], [1, 3, 1, 4, 3, 4], lag=lag)
    # Independent matrix reference with known centered differences.
    residuals = np.array([3, 0, 4, -2, -2, -1]) - 1 / 3
    distance = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    kernel = np.maximum(1 - distance / (lag + 1), 0)
    se = np.sqrt(residuals @ kernel @ residuals) / 6
    assert result.n == 6
    assert result.lag == lag
    assert result.mean_difference == pytest.approx(1 / 3)
    assert result.standard_error == pytest.approx(se)
    assert result.lower == pytest.approx(1 / 3 - 1.95996398454 * se)
    assert result.upper == pytest.approx(1 / 3 + 1.95996398454 * se)


def test_constant_improvement_has_zero_width_interval():
    result = paired_loss_comparison([2, 0, 1], [3, 1, 2], lag=1)
    assert result.standard_error == 0
    assert result.lower == result.upper == result.mean_difference == -1


@pytest.mark.parametrize(
    "model,baseline",
    [
        ([1], [1]),
        ([1, 2], [1, 2, 3]),
        ([[1, 2]], [[1, 2]]),
        ([0, np.nan, 1], [1, 2, 3]),
        ([1, 2, 3], [1, np.inf, 3]),
    ],
)
def test_invalid_losses_cannot_compress_or_broadcast_pairs(model, baseline):
    with pytest.raises(ValueError):
        paired_loss_comparison(model, baseline, lag=0)


@pytest.mark.parametrize("lag", [-1, 2, 0.5, True])
def test_invalid_lag(lag):
    with pytest.raises(ValueError):
        paired_loss_comparison([1, 2], [2, 1], lag=lag)


def test_unsorted_nested_and_identical_windows():
    windows = [(2, 7), (1, 3), (3, 4), (4, 5), (6, 7), (4, 5)]
    starts = [date(2025, 1, a) for a, _ in windows]
    ends = [date(2025, 1, b) for _, b in windows]
    summary = label_overlap_summary(starts, ends)
    assert summary.n == 6
    assert summary.overlapping_pairs == 6
    assert summary.disjoint_count == 4


def test_touching_windows_share_no_increment():
    summary = label_overlap_summary(
        [date(2025, 1, 1), date(2025, 1, 3)], [date(2025, 1, 3), date(2025, 1, 5)]
    )
    assert summary.overlapping_pairs == 0
    assert summary.disjoint_count == 2


@pytest.mark.parametrize("ends", [[], [date(2025, 1, 2)], [date(2025, 1, 1)]])
def test_interval_must_have_one_strictly_later_end(ends):
    with pytest.raises(ValueError):
        label_overlap_summary([date(2025, 1, 2)], ends)


@pytest.mark.parametrize("masked_side", [0, 1])
def test_masked_pairs_and_endpoints_are_rejected_before_conversion(masked_side):
    losses = [[1, 2], [3, 4]]
    windows = [[date(2025, 1, 1), date(2025, 1, 3)], [date(2025, 1, 3), date(2025, 1, 5)]]
    for pair in (losses, windows):
        pair[masked_side] = np.ma.array(pair[masked_side], mask=[True, False])
    with pytest.raises(ValueError, match="masked"):
        paired_loss_comparison(*losses, lag=0)
    with pytest.raises(ValueError, match="masked"):
        label_overlap_summary(*windows)


def test_large_finite_losses_have_finite_interval_when_representable():
    result = paired_loss_comparison([1e200, 0], [0, 1e200], lag=1)
    assert result.standard_error == pytest.approx(5e199)
    assert np.isfinite([result.lower, result.upper]).all()


def test_unrepresentable_interval_is_rejected():
    largest = np.finfo(float).max
    with pytest.raises(ValueError):
        paired_loss_comparison([largest, 0], [0, largest], lag=0)


def test_sensitivity_windows_offsets_and_bootstrap():
    from joseph_mini.experimental.paired import paired_sensitivity

    kwargs = {
        "lags": [0, 1],
        "horizon": 2,
        "block_length": 2,
        "trials": 100,
        "seed": 7,
        "subperiods": [(0, 3), (3, 6)],
        "rolling_window": 3,
    }
    result = paired_sensitivity([0, 1, 2, 3, 4, 5], [0] * 6, **kwargs)
    assert result == paired_sensitivity([0, 1, 2, 3, 4, 5], [0] * 6, **kwargs)
    assert [x.mean_difference for x in result.offsets] == pytest.approx([2, 3])
    assert [x.mean_difference for x in result.subperiods] == pytest.approx([1, 4])
    assert [x.mean_difference for x in result.rolling] == pytest.approx([1, 2, 3, 4])
    rng = np.random.default_rng(7)
    means = [
        np.mean(np.concatenate([np.arange(i, i + 2) for i in rng.integers(0, 5, 3)]))
        for _ in range(100)
    ]
    assert [result.bootstrap_lower, result.bootstrap_upper] == pytest.approx(
        np.quantile(means, [0.025, 0.975])
    )


@pytest.mark.parametrize(
    "change",
    [
        {"horizon": 0},
        {"block_length": 7},
        {"trials": 0},
        {"seed": -1},
        {"rolling_window": 0},
        {"subperiods": [(2, 7)]},
        {"lags": []},
    ],
)
def test_sensitivity_rejects_invalid_settings(change):
    from joseph_mini.experimental.paired import paired_sensitivity

    kwargs = {
        "lags": [0],
        "horizon": 2,
        "block_length": 2,
        "trials": 5,
        "seed": 0,
        "subperiods": [(0, 6)],
        "rolling_window": 2,
    }
    kwargs.update(change)
    with pytest.raises(ValueError):
        paired_sensitivity([0, 1, 2, 3, 4, 5], [0] * 6, **kwargs)


def test_sensitivity_large_finite_and_offset_metadata():
    from joseph_mini.experimental.paired import paired_sensitivity

    options = {
        "lags": [0],
        "horizon": 3,
        "block_length": 2,
        "trials": 30,
        "seed": 8,
        "subperiods": [(0, 4)],
        "rolling_window": 2,
    }
    constant = paired_sensitivity([1e308] * 8, [0] * 8, **options)
    assert constant.bootstrap_lower == pytest.approx(1e308)
    assert constant.bootstrap_upper == pytest.approx(1e308)
    assert [(x.start, x.end, x.stride, x.count) for x in constant.offsets] == [
        (0, 8, 3, 3),
        (1, 8, 3, 3),
        (2, 8, 3, 2),
    ]
    mixed = paired_sensitivity([1e308, -1e308] * 50, [0] * 100, **options)
    assert np.isfinite(
        [
            mixed.bootstrap_lower,
            mixed.bootstrap_upper,
            *(x.mean_difference for x in mixed.offsets),
            *(x.mean_difference for x in mixed.subperiods),
            *(x.mean_difference for x in mixed.rolling),
        ]
    ).all()


@pytest.mark.parametrize("block_length,trials", [(4, 10), (2, 1)])
def test_sensitivity_rejects_degenerate_bootstrap(block_length, trials):
    from joseph_mini.experimental.paired import paired_sensitivity

    with pytest.raises(ValueError):
        paired_sensitivity(
            [1, 2, 3, 4],
            [0] * 4,
            lags=[0],
            horizon=2,
            block_length=block_length,
            trials=trials,
            seed=0,
            subperiods=[],
            rolling_window=2,
        )
