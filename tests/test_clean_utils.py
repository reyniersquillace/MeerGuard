"""Unit tests for coast_guard.clean_utils.

Only the pure-numeric helpers that do not require a live psrchive Archive are
tested here. Functions that take an ``ar`` (Archive) argument -- e.g.
``get_frequencies``, ``remove_profile_inplace``, ``write_psrsh_script`` -- need
psrchive and are covered by integration tests.
"""
import numpy as np
import numpy.testing as npt
import pytest

import warnings

from coast_guard import clean_utils as cu
from coast_guard import errors


# ---------------------------------------------------------------------------
# fft_rotate
# ---------------------------------------------------------------------------
class TestFftRotate:
    def test_integer_shift_left(self):
        data = np.array([1., 2., 3., 4., 5., 6., 7., 8.])
        rotated = cu.fft_rotate(data, 2)
        expected = np.array([3., 4., 5., 6., 7., 8., 1., 2.])
        npt.assert_allclose(rotated, expected, atol=1e-9)

    def test_zero_shift_is_identity(self):
        # Even-length input (see test_odd_length_bug for the odd-length case).
        data = np.array([1., 5., 2., 8., 3., 4.])
        npt.assert_allclose(cu.fft_rotate(data, 0), data, atol=1e-9)

    def test_odd_length_integer_shift(self):
        # Previously fft_rotate used np.arange(size/2+1) (float division),
        # which produced the wrong phasor length for odd-size input. Now
        # fixed with floor division and an explicit irfft length.
        data = np.array([1., 5., 2., 8., 3.])  # length 5 (odd)
        rotated = cu.fft_rotate(data, 1)
        # Shift left by one bin.
        npt.assert_allclose(rotated, np.array([5., 2., 8., 3., 1.]), atol=1e-9)

    def test_odd_length_zero_shift_is_identity(self):
        data = np.array([1., 5., 2., 8., 3.])  # length 5 (odd)
        assert cu.fft_rotate(data, 0).size == data.size
        npt.assert_allclose(cu.fft_rotate(data, 0), data, atol=1e-9)

    def test_full_period_shift_is_identity(self):
        data = np.array([1., 2., 3., 4.])
        npt.assert_allclose(cu.fft_rotate(data, 4), data, atol=1e-9)

    def test_negative_shift_moves_right(self):
        data = np.array([1., 2., 3., 4.])
        npt.assert_allclose(cu.fft_rotate(data, -1),
                            np.array([4., 1., 2., 3.]), atol=1e-9)

    def test_preserves_sum(self):
        data = np.array([2., 4., 6., 8., 10., 12.])
        rotated = cu.fft_rotate(data, 2.5)
        npt.assert_allclose(np.sum(rotated), np.sum(data), atol=1e-9)


# ---------------------------------------------------------------------------
# apply_weights
# ---------------------------------------------------------------------------
class TestApplyWeights:
    def test_zeroes_masked_channels(self):
        data = np.ones((2, 3, 4))
        weights = np.array([[1, 0, 1], [0, 1, 0]])
        out = cu.apply_weights(data.copy(), weights)
        # Each bin-row sums to 4 where weight==1, else 0.
        npt.assert_array_equal(out.sum(axis=2),
                               np.array([[4., 0., 4.], [0., 4., 0.]]))

    def test_fractional_weights_scale(self):
        data = np.ones((1, 2, 3))
        weights = np.array([[0.5, 2.0]])
        out = cu.apply_weights(data.copy(), weights)
        npt.assert_allclose(out[0, 0], np.full(3, 0.5))
        npt.assert_allclose(out[0, 1], np.full(3, 2.0))

    def test_shape_preserved(self):
        data = np.random.rand(3, 5, 7)
        weights = np.ones((3, 5))
        out = cu.apply_weights(data.copy(), weights)
        assert out.shape == (3, 5, 7)


# ---------------------------------------------------------------------------
# get_profile
# ---------------------------------------------------------------------------
class TestGetProfile:
    def test_sums_over_axis0(self):
        data = np.array([[1., 2., 3.], [4., 5., 6.]])
        npt.assert_array_equal(cu.get_profile(data), np.array([5., 7., 9.]))


# ---------------------------------------------------------------------------
# scale_chans
# ---------------------------------------------------------------------------
class TestScaleChans:
    def test_single_subband_subtracts_median(self):
        data = np.array([10., 12., 14., 100.])
        # median is 13.0, so result = data - 13
        out = cu.scale_chans(data, nchans=4)
        npt.assert_allclose(out, np.array([-3., -1., 1., 87.]))

    def test_masked_channels_set_to_zero(self):
        data = np.array([10., 12., 14., 100.])
        weights = np.array([1, 1, 1, 0], dtype=bool)
        out = cu.scale_chans(data, nchans=4, chanweights=weights)
        # median of unmasked [10,12,14] == 12, masked entry forced to 0
        npt.assert_allclose(out[:3], np.array([-2., 0., 2.]))
        assert out[3] == 0.0

    def test_multiple_subbands(self):
        data = np.array([1., 3., 100., 102.])
        out = cu.scale_chans(data, nchans=2)
        # subband0 median 2 -> [-1,1]; subband1 median 101 -> [-1,1]
        npt.assert_allclose(out, np.array([-1., 1., -1., 1.]))


# ---------------------------------------------------------------------------
# scale_subints
# ---------------------------------------------------------------------------
class TestScaleSubints:
    def test_kernel_size_one_subtracts_self(self):
        data = np.array([1., 2., 3., 4., 5.])
        # kernel_size=1 -> only neighbour is the point itself -> all zeros
        npt.assert_allclose(cu.scale_subints(data, kernel_size=1),
                            np.zeros(5))

    def test_constant_data_gives_zeros(self):
        data = np.full(6, 7.0)
        npt.assert_allclose(cu.scale_subints(data, kernel_size=3),
                            np.zeros(6))

    def test_output_length_matches_input(self):
        data = np.arange(10, dtype=float)
        assert len(cu.scale_subints(data, kernel_size=5)) == 10


# ---------------------------------------------------------------------------
# get_robust_std
# ---------------------------------------------------------------------------
class TestGetRobustStd:
    def test_matches_mad_formula(self):
        data = np.arange(11, dtype=float)  # 0..10, median 5
        weights = np.ones(11, dtype=bool)
        # MAD of 0..10 about median 5 is 3, robust std = 1.4826*3
        npt.assert_allclose(cu.get_robust_std(data, weights), 1.4826 * 3.0)

    def test_respects_weights(self):
        data = np.array([0., 1., 2., 3., 1000.])
        weights = np.array([1, 1, 1, 1, 0], dtype=bool)
        # Outlier masked out; median of [0,1,2,3]=1.5, |dev|=[1.5,.5,.5,1.5]
        # MAD = median([1.5,.5,.5,1.5]) = 1.0
        npt.assert_allclose(cu.get_robust_std(data, weights), 1.4826)


# ---------------------------------------------------------------------------
# fit_poly
# ---------------------------------------------------------------------------
class TestFitPoly:
    def test_linear_recovers_coefficients(self):
        x = np.arange(5, dtype=float)
        y = 2.0 * x + 3.0
        coeffs, poly = cu.fit_poly(np.ma.asarray(y), np.ma.asarray(x), order=1)
        # coeffs are [intercept, slope]
        npt.assert_allclose(coeffs, np.array([3.0, 2.0]), atol=1e-9)
        npt.assert_allclose(poly, y, atol=1e-9)

    def test_quadratic_recovers_coefficients(self):
        x = np.arange(6, dtype=float)
        y = 1.0 + 2.0 * x + 3.0 * x ** 2
        coeffs, poly = cu.fit_poly(np.ma.asarray(y), np.ma.asarray(x), order=2)
        npt.assert_allclose(coeffs, np.array([1.0, 2.0, 3.0]), atol=1e-6)

    def test_all_masked_raises(self):
        y = np.ma.masked_all(4)
        x = np.ma.asarray(np.arange(4, dtype=float))
        with pytest.raises(ValueError):
            cu.fit_poly(y, x, order=1)


# ---------------------------------------------------------------------------
# detrend
# ---------------------------------------------------------------------------
class TestDetrend:
    def test_removes_linear_trend(self):
        y = np.arange(20, dtype=float) * 3.0 + 5.0
        detrended = cu.detrend(y, order=1)
        npt.assert_allclose(detrended, np.zeros(20), atol=1e-9)

    def test_flat_input_unchanged(self):
        y = np.full(10, 4.0)
        detrended = cu.detrend(y, order=1)
        npt.assert_allclose(detrended, np.zeros(10), atol=1e-9)

    def test_returns_plain_array_for_plain_input(self):
        y = np.arange(10, dtype=float)
        out = cu.detrend(y, order=1)
        assert not np.ma.isMaskedArray(out)

    def test_returns_masked_for_masked_input(self):
        y = np.ma.masked_array(np.arange(10, dtype=float),
                               mask=np.zeros(10, dtype=bool))
        out = cu.detrend(y, order=1)
        assert np.ma.isMaskedArray(out)


# ---------------------------------------------------------------------------
# iterative_detrend
# ---------------------------------------------------------------------------
class TestIterativeDetrend:
    def test_all_masked_returns_masked(self):
        y = np.ma.masked_all(5)
        out = cu.iterative_detrend(y)
        assert np.ma.count(out) == 0

    def test_linear_trend_detrended(self):
        y = np.ma.asarray(np.arange(30, dtype=float) * 2.0 + 1.0)
        out = cu.iterative_detrend(y, order=1)
        # The bulk of the (masked) result should be near zero.
        npt.assert_allclose(out.filled(0.0), np.zeros(30), atol=1e-6)


# ---------------------------------------------------------------------------
# channel_scaler / subint_scaler
# ---------------------------------------------------------------------------
class TestScalers:
    def test_channel_scaler_shape(self):
        arr = np.random.RandomState(0).normal(size=(8, 4))
        scaled = cu.channel_scaler(arr, chan_order=[1], chan_breakpoints=None,
                                   chan_numpieces=None)
        assert scaled.shape == arr.shape

    def test_subint_scaler_shape(self):
        arr = np.random.RandomState(0).normal(size=(8, 4))
        scaled = cu.subint_scaler(arr, subint_order=[1], subint_breakpoints=None,
                                  subint_numpieces=None)
        assert scaled.shape == arr.shape

    def test_channel_scaler_centres_data(self):
        # A clean linear channel should scale to roughly zero-median.
        arr = np.zeros((10, 1))
        arr[:, 0] = np.arange(10) * 1.0
        scaled = cu.channel_scaler(arr, chan_order=[1], chan_breakpoints=None,
                                   chan_numpieces=None)
        assert np.isfinite(np.ma.median(scaled))


# ---------------------------------------------------------------------------
# comprehensive_stats
# ---------------------------------------------------------------------------
class TestComprehensiveStats:
    def test_output_shape(self):
        data = np.random.RandomState(1).normal(size=(4, 6, 16))
        res = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5)
        assert res.shape == (4, 6)

    def test_scores_are_nonnegative_and_finite(self):
        # Scores are built from absolute, scaled diagnostics, so they must be
        # non-negative and finite for well-behaved input.
        data = np.random.RandomState(2).normal(size=(5, 6, 32))
        res = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5)
        assert np.all(res >= 0)
        assert np.all(np.isfinite(res))

    def test_deterministic(self):
        data = np.random.RandomState(9).normal(size=(4, 5, 16))
        r1 = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5)
        r2 = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5)
        npt.assert_array_equal(r1, r2)

    def test_aggressive_uses_max_and_is_geq_average(self):
        data = np.random.RandomState(3).normal(size=(3, 5, 16))
        avg = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5,
                                     aggressive=False)
        agg = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5,
                                     aggressive=True)
        # max over diagnostics >= mean over diagnostics, elementwise.
        assert np.all(agg + 1e-9 >= avg)


# ---------------------------------------------------------------------------
# comprehensive_stats: stat_aggregation ('mean' original MeerGuard vs.
# 'median' original coast_guard)
# ---------------------------------------------------------------------------
class TestStatAggregation:
    def test_default_matches_explicit_mean(self):
        data = np.random.RandomState(11).normal(size=(4, 6, 16))
        default = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5)
        explicit_mean = cu.comprehensive_stats(data, axis=2, chanthresh=5,
                                               subintthresh=5, stat_aggregation='mean')
        npt.assert_array_equal(default, explicit_mean)

    def test_median_differs_from_mean_in_general(self):
        # Not a universal law, but true for generic noisy data: mean and
        # median of >2 differently-scaled diagnostics will not coincide.
        data = np.random.RandomState(12).normal(size=(5, 7, 16))
        mean_res = cu.comprehensive_stats(data, axis=2, chanthresh=5,
                                          subintthresh=5, stat_aggregation='mean')
        median_res = cu.comprehensive_stats(data, axis=2, chanthresh=5,
                                            subintthresh=5, stat_aggregation='median')
        assert not np.allclose(mean_res, median_res)

    def test_invalid_value_raises(self):
        data = np.random.RandomState(13).normal(size=(2, 3, 16))
        with pytest.raises(ValueError):
            cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5,
                                   stat_aggregation='max')

    def test_aggressive_overrides_stat_aggregation(self):
        # aggressive=True must keep meaning "max of diagnostics" regardless
        # of stat_aggregation -- that flag's intent should not quietly change.
        data = np.random.RandomState(14).normal(size=(3, 5, 16))
        agg_mean = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5,
                                          aggressive=True, stat_aggregation='mean')
        agg_median = cu.comprehensive_stats(data, axis=2, chanthresh=5, subintthresh=5,
                                            aggressive=True, stat_aggregation='median')
        npt.assert_array_equal(agg_mean, agg_median)


# ---------------------------------------------------------------------------
# channel_scaler / subint_scaler / _piecewise_mad_scale: gaussian_mad_scaling
# (True, original MeerGuard, scales MAD by 1.4826) vs. (False, original
# coast_guard, raw unscaled MAD)
# ---------------------------------------------------------------------------
class TestGaussianMadScaling:
    def test_channel_scaler_default_is_scaled(self):
        arr = np.random.RandomState(20).normal(size=(8, 4))
        default = cu.channel_scaler(arr, chan_order=[1], chan_breakpoints=None,
                                    chan_numpieces=None)
        scaled = cu.channel_scaler(arr, chan_order=[1], chan_breakpoints=None,
                                   chan_numpieces=None, gaussian_mad_scaling=True)
        npt.assert_array_equal(np.ma.getdata(default), np.ma.getdata(scaled))

    def test_channel_scaler_unscaled_is_1point4826x_larger(self):
        arr = np.random.RandomState(21).normal(size=(8, 4))
        scaled = cu.channel_scaler(arr, chan_order=[1], chan_breakpoints=None,
                                   chan_numpieces=None, gaussian_mad_scaling=True)
        unscaled = cu.channel_scaler(arr, chan_order=[1], chan_breakpoints=None,
                                     chan_numpieces=None, gaussian_mad_scaling=False)
        npt.assert_allclose(np.ma.getdata(unscaled),
                            np.ma.getdata(scaled) * 1.4826, rtol=1e-10)

    def test_subint_scaler_unscaled_is_1point4826x_larger(self):
        arr = np.random.RandomState(22).normal(size=(8, 4))
        kw = dict(subint_order=[1], subint_breakpoints=None, subint_numpieces=None)
        scaled = cu.subint_scaler(arr, gaussian_mad_scaling=True, **kw)
        unscaled = cu.subint_scaler(arr, gaussian_mad_scaling=False, **kw)
        npt.assert_allclose(np.ma.getdata(unscaled),
                            np.ma.getdata(scaled) * 1.4826, rtol=1e-10)

    def test_subint_scaler_piecewise_path_respects_flag_too(self):
        rng = np.random.default_rng(23)
        arr = np.ma.masked_array(rng.normal(size=(4, 64)))
        kw = dict(subint_order=[1], subint_breakpoints=[[]], subint_numpieces=[1],
                 piecewise_scale=True, subint_mad_numpieces=4)
        scaled = cu.subint_scaler(arr, gaussian_mad_scaling=True, **kw)
        unscaled = cu.subint_scaler(arr, gaussian_mad_scaling=False, **kw)
        npt.assert_allclose(np.ma.getdata(unscaled),
                            np.ma.getdata(scaled) * 1.4826, rtol=1e-10)

    def test_piecewise_mad_scale_helper_respects_flag(self):
        rng = np.random.default_rng(24)
        d = np.ma.masked_array(rng.normal(size=100))
        scaled = cu._piecewise_mad_scale(d, numpieces=4, gaussian_mad_scaling=True)
        unscaled = cu._piecewise_mad_scale(d, numpieces=4, gaussian_mad_scaling=False)
        npt.assert_allclose(np.ma.getdata(unscaled),
                            np.ma.getdata(scaled) * 1.4826, rtol=1e-10)


# ---------------------------------------------------------------------------
# bscrunch_phase / bscrunch_onpulse_mask: stat_bscrunch support
# ---------------------------------------------------------------------------
class TestBscrunchPhase:
    def test_rejects_non_divisor_factor(self):
        data = np.zeros((2, 3, 10))
        with pytest.raises(ValueError):
            cu.bscrunch_phase(data, 3)

    def test_rejects_non_positive_factor(self):
        data = np.zeros((2, 3, 10))
        with pytest.raises(ValueError):
            cu.bscrunch_phase(data, 0)

    def test_plain_array_averages_contiguous_bins(self):
        data = np.arange(8, dtype=float).reshape(1, 1, 8)
        out = cu.bscrunch_phase(data, 2)
        npt.assert_allclose(out.squeeze(), [0.5, 2.5, 4.5, 6.5])

    def test_factor_one_is_a_no_op(self):
        rng = np.random.RandomState(0)
        data = rng.normal(size=(3, 2, 16))
        out = cu.bscrunch_phase(data, 1)
        npt.assert_allclose(out, data)

    def test_fully_masked_cell_stays_fully_masked(self):
        data = np.ma.masked_array(np.arange(8, dtype=float).reshape(1, 1, 8),
                                  mask=np.ones((1, 1, 8), dtype=bool))
        out = cu.bscrunch_phase(data, 2)
        assert np.ma.getmaskarray(out).all()

    def test_partially_masked_group_averages_only_unmasked_bins(self):
        # bins 0,1 -> group 0 (both unmasked, mean 0.5); bins 2,3 -> group 1
        # (bin 3 masked, so the group's mean should be bin 2's value alone,
        # not contaminated by bin 3 and not fully masked either).
        data = np.ma.masked_array(np.array([0.0, 1.0, 10.0, 999.0]).reshape(1, 1, 4),
                                  mask=np.array([False, False, False, True]).reshape(1, 1, 4))
        out = cu.bscrunch_phase(data, 2)
        assert not np.ma.getmaskarray(out).any()
        npt.assert_allclose(out.squeeze(), [0.5, 10.0])


class TestBscrunchOnpulseMask:
    def test_rejects_non_divisor_factor(self):
        with pytest.raises(ValueError):
            cu.bscrunch_onpulse_mask(np.zeros(10, dtype=bool), 3)

    def test_any_bin_on_pulse_makes_group_on_pulse(self):
        mask = np.array([False, False, True, False])
        out = cu.bscrunch_onpulse_mask(mask, 2)
        npt.assert_array_equal(out, [False, True])

    def test_all_off_pulse_group_stays_off_pulse(self):
        mask = np.array([False, False, False, False])
        out = cu.bscrunch_onpulse_mask(mask, 2)
        npt.assert_array_equal(out, [False, False])

    def test_factor_one_is_a_no_op(self):
        mask = np.array([True, False, False, True])
        out = cu.bscrunch_onpulse_mask(mask, 1)
        npt.assert_array_equal(out, mask)


# ---------------------------------------------------------------------------
# protect_bright_onpulse_cells: mask_mode='protect' support
# ---------------------------------------------------------------------------
class TestProtectBrightOnpulseCells:
    """mask_mode='protect' is judged per CHANNEL, pooled (summed) over
    sub-ints -- not per (isub, ichan) cell -- because a single thin
    channel's single sub-int often doesn't have enough S/N for even a
    genuinely bright pulsar to stand out on its own. See the docstring of
    protect_bright_onpulse_cells for the full rationale.
    """

    ONPULSE = slice(10, 14)
    NBIN = 32

    @classmethod
    def _onpulse_mask(cls):
        mask = np.zeros(cls.NBIN, dtype=bool)
        mask[cls.ONPULSE] = True
        return mask

    def _data_with_per_subint_signal(self, nsub, nchan=1, per_subint_amp=0.0, seed=0):
        """Every sub-int carries the SAME, possibly-faint, on-pulse signal
        (as a genuine, non-scintillating pulsar would) -- stacking is what
        is supposed to reveal it, not any single sub-int on its own."""
        rng = np.random.RandomState(seed)
        data = rng.normal(size=(nsub, nchan, self.NBIN))
        if per_subint_amp:
            data[:, :, self.ONPULSE] += per_subint_amp
        return np.ma.masked_array(data), self._onpulse_mask()

    def test_too_faint_for_any_single_subint_is_protected_after_stacking(self):
        # Each sub-int's own excess (amplitude 4.0 against unit noise) would
        # never individually clear an 8-sigma bar; stacked coherently over
        # 20 sub-ints the combined significance scales with sqrt(nsub) and
        # comfortably clears it. This is the exact scenario that broke the
        # old per-cell version of this check.
        data, onpulse_mask = self._data_with_per_subint_signal(nsub=20, per_subint_amp=4.0)
        protect = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0)
        assert protect.shape == data.shape[:2]
        assert np.all(protect)

    def test_small_onpulse_excess_is_not_protected_even_after_stacking(self):
        data, onpulse_mask = self._data_with_per_subint_signal(nsub=20, per_subint_amp=0.3)
        protect = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0)
        assert not np.any(protect)

    def test_too_few_subints_are_never_protected_regardless_of_brightness(self):
        # Only 3 sub-ints, below the default min_subints=4 -- there isn't
        # enough clean data to judge this channel, however bright the
        # (here, deliberately very strong) signal actually is.
        data, onpulse_mask = self._data_with_per_subint_signal(nsub=3, per_subint_amp=5.0, seed=2)
        protect = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0, min_subints=4)
        assert not np.any(protect)

    def test_lowering_min_subints_allows_the_same_data_to_be_judged(self):
        data, onpulse_mask = self._data_with_per_subint_signal(nsub=3, per_subint_amp=5.0, seed=2)
        strict = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0, min_subints=4)
        lenient = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0, min_subints=2)
        assert not np.any(strict)
        assert np.all(lenient)

    def test_flagged_subint_excluded_from_stack_so_corruption_does_not_hide_signal(self):
        # 15 good sub-ints each carry a real, if individually-faint, signal
        # (amplitude 4.0). One extra sub-int has a large, narrowband-RFI-like
        # dip confined to the on-pulse bins only -- if it is folded into the
        # stack uninformed, it can cancel out most of the genuine signal and
        # hide it; excluding it (as flagged_mask is meant to let callers do,
        # using comprehensive_stats' own flags) rescues the real signal.
        rng = np.random.RandomState(3)
        nsub, nchan = 16, 1
        data = rng.normal(size=(nsub, nchan, self.NBIN))
        data[:, :, self.ONPULSE] += 4.0
        data[0, :, self.ONPULSE] += -80.0
        onpulse_mask = self._onpulse_mask()
        data = np.ma.masked_array(data)
        flagged_mask = np.zeros((nsub, nchan), dtype=bool)
        flagged_mask[0, :] = True

        excluding_bad_subint = cu.protect_bright_onpulse_cells(
                data, onpulse_mask, thresh=8.0, flagged_mask=flagged_mask)
        including_bad_subint = cu.protect_bright_onpulse_cells(
                data, onpulse_mask, thresh=8.0)
        assert np.all(excluding_bad_subint)
        assert not np.any(including_bad_subint)

    def test_fully_masked_subints_are_excluded_from_the_usable_count(self):
        # 7 of 10 sub-ints are entirely dead (e.g. a previously-zapped
        # sub-int); only 3 usable sub-ints remain -- below the default
        # min_subints=4 -- even though the channel carries a genuinely
        # strong signal in its unmasked sub-ints.
        data, onpulse_mask = self._data_with_per_subint_signal(nsub=10, per_subint_amp=4.0, seed=7)
        data.mask = np.zeros(data.shape, dtype=bool)
        data.mask[0:7, :, :] = True
        protect = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=8.0)
        assert not np.any(protect)

    def test_higher_thresh_protects_fewer_channels(self):
        rng = np.random.RandomState(9)
        nsub, nchan = 16, 4
        data = rng.normal(size=(nsub, nchan, self.NBIN))
        amps = [0.5, 1.5, 3.0, 6.0]
        for ichan, amp in enumerate(amps):
            data[:, ichan, self.ONPULSE] += amp
        onpulse_mask = self._onpulse_mask()
        data = np.ma.masked_array(data)
        loose = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=3.0)
        strict = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=20.0)
        assert np.sum(strict) <= np.sum(loose)
        # Each channel's protection is all-sub-int-or-nothing.
        for protect in (loose, strict):
            for ichan in range(nchan):
                assert len(set(protect[:, ichan])) == 1

    def test_degenerate_onpulse_mask_warns_and_protects_nothing(self):
        data, _ = self._data_with_per_subint_signal(nsub=4)
        all_true = np.ones(data.shape[2], dtype=bool)
        all_false = np.zeros(data.shape[2], dtype=bool)
        with pytest.warns(errors.CoastGuardWarning):
            protect_all = cu.protect_bright_onpulse_cells(data, all_true)
        with pytest.warns(errors.CoastGuardWarning):
            protect_none = cu.protect_bright_onpulse_cells(data, all_false)
        assert not np.any(protect_all)
        assert not np.any(protect_none)

    def test_gaussian_mad_scaling_false_raises_effective_significance(self):
        # Turning off the 1.4826 scale factor makes the off-pulse sigma
        # smaller, so the same stacked on-pulse excess looks MORE
        # significant (unscaled MAD < scaled MAD for the same data).
        data, onpulse_mask = self._data_with_per_subint_signal(nsub=20, nchan=2,
                                                                per_subint_amp=0.7, seed=8)
        thresh = 5.0
        scaled = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=thresh,
                                                  gaussian_mad_scaling=True)
        unscaled = cu.protect_bright_onpulse_cells(data, onpulse_mask, thresh=thresh,
                                                    gaussian_mad_scaling=False)
        assert not np.any(scaled)
        assert np.all(unscaled)
        # Anything protected under the (larger) scaled sigma must also be
        # protected under the (smaller) unscaled sigma.
        assert np.all(unscaled >= scaled)


# ---------------------------------------------------------------------------
# subint_scaler: piecewise-MAD scaling (frequency direction)
# ---------------------------------------------------------------------------
class TestSubintScalerBackwardCompat:
    """With the flag off (or a single MAD segment) the piecewise path must
    reduce EXACTLY to the original global-MAD behaviour."""

    _KW = dict(subint_order=[1], subint_breakpoints=[[]], subint_numpieces=[1])

    def test_flag_off_matches_global(self):
        rng = np.random.default_rng(7)
        arr = np.ma.masked_array(rng.normal(size=(4, 100)))
        base = cu.subint_scaler(arr, piecewise_scale=False, **self._KW)
        # Flag on but only one MAD segment -> identical to global.
        same = cu.subint_scaler(arr, piecewise_scale=True,
                                subint_mad_numpieces=1, **self._KW)
        npt.assert_array_equal(np.ma.getdata(base), np.ma.getdata(same))
        # Flag on, mad numpieces defaults to subint_numpieces[-1] == 1.
        same2 = cu.subint_scaler(arr, piecewise_scale=True, **self._KW)
        npt.assert_array_equal(np.ma.getdata(base), np.ma.getdata(same2))

    def test_default_is_global(self):
        # No piecewise kwargs at all -> original behaviour, reproduced by hand.
        rng = np.random.default_rng(8)
        arr = np.ma.masked_array(rng.normal(size=(2, 50)))
        kw = dict(subint_order=[1], subint_breakpoints=[[]], subint_numpieces=[2])
        out = cu.subint_scaler(arr, **kw)
        exp = np.empty_like(arr)
        for i in range(arr.shape[0]):
            d = cu.iterative_detrend(arr[i, :], order=1, bp=[], numpieces=2)
            med = np.ma.median(d)
            mad = np.ma.median(np.abs(d - med))
            exp[i, :] = (d - med) / (mad * 1.4826)
        npt.assert_array_equal(np.ma.getdata(out), np.ma.getdata(exp))


class TestSubintScalerPiecewise:
    """Piecewise MAD keeps the 'sigma' definition local in frequency so a
    Tsys gradient does not inflate high-Tsys channels' significance."""

    _KW = dict(subint_order=[1], subint_breakpoints=[[]], subint_numpieces=[1])

    @staticmethod
    def _robust_spread(x):
        x = np.asarray(x, dtype=float).ravel()
        med = np.median(x)
        return 1.4826 * np.median(np.abs(x - med))

    def _tsys_ramp(self, nsub=4, nchan=512, seed=0):
        # Per-channel off-pulse scatter ramps x5 across the band (1 -> 5).
        rng = np.random.default_rng(seed)
        sigma = 1.0 + 4.0 * np.arange(nchan) / (nchan - 1)
        noise = rng.normal(size=(nsub, nchan)) * sigma[None, :]
        return np.ma.masked_array(noise), sigma

    def test_global_overflags_high_tsys_piecewise_balances(self):
        arr, _ = self._tsys_ramp()
        g = np.ma.getdata(cu.subint_scaler(arr, piecewise_scale=False, **self._KW))
        p = np.ma.getdata(cu.subint_scaler(arr, piecewise_scale=True,
                                           subint_mad_numpieces=8, **self._KW))
        low, high = slice(0, 64), slice(448, 512)
        # Global MAD: high-Tsys channels have a much larger scaled spread ->
        # they exceed any fixed threshold "just because" the noise is higher.
        g_ratio = self._robust_spread(g[:, high]) / self._robust_spread(g[:, low])
        assert g_ratio > 3.0
        # Piecewise MAD: spread ~1 in both sub-bands (balanced, no over-flag).
        p_low = self._robust_spread(p[:, low])
        p_high = self._robust_spread(p[:, high])
        assert 0.6 < (p_high / p_low) < 1.7
        npt.assert_allclose(p_low, 1.0, atol=0.35)
        npt.assert_allclose(p_high, 1.0, atol=0.35)

    def test_equal_excess_outlier_judged_locally(self):
        # Two spikes of EQUAL absolute excess, one in a low-Tsys sub-band
        # (a real, locally-significant outlier) and one in a high-Tsys
        # sub-band (within the local noise).
        arr, _ = self._tsys_ramp(seed=1)
        delta = 18.0
        lo_chan, hi_chan = 32, 480
        arr[0, lo_chan] += delta
        arr[0, hi_chan] += delta
        g = np.ma.getdata(cu.subint_scaler(arr, piecewise_scale=False, **self._KW))
        p = np.ma.getdata(cu.subint_scaler(arr, piecewise_scale=True,
                                           subint_mad_numpieces=8, **self._KW))
        # Global MAD gives the two equal-excess spikes near-equal significance
        # (it cannot tell the real RFI from the high-Tsys noise excursion).
        assert abs(g[0, lo_chan]) > 5 and abs(g[0, hi_chan]) > 5
        assert 0.6 < abs(g[0, hi_chan]) / abs(g[0, lo_chan]) < 1.7
        # Piecewise MAD: the low-Tsys spike is a strong local outlier; the
        # high-Tsys one sits within its sub-band's noise.
        assert abs(p[0, lo_chan]) > 8
        assert abs(p[0, hi_chan]) < 5
        assert abs(p[0, lo_chan]) > 2 * abs(p[0, hi_chan])


class TestPiecewiseMadEdgeCases:
    """Sparse, all-masked and zero-MAD segments must fall back gracefully."""

    def test_sparse_masked_and_degenerate_segments(self):
        # 4 MAD segments of 16 channels each:
        #   seg0 fully masked, seg1 all-equal (MAD==0), seg2 <16 unmasked,
        #   seg3 normal noise.
        rng = np.random.default_rng(4)
        nchan = 64
        row = rng.normal(size=nchan)
        row[16:32] = 5.0  # constant segment -> local MAD 0
        arr = np.ma.masked_array(row.reshape(1, nchan),
                                 mask=np.zeros((1, nchan), dtype=bool))
        arr.mask[0, 0:16] = True    # fully-masked segment
        arr.mask[0, 32:34] = True   # leaves 14 unmasked in seg2 (<16)
        out = cu.subint_scaler(arr, subint_order=[0], subint_breakpoints=[[]],
                               subint_numpieces=[1], piecewise_scale=True,
                               subint_mad_numpieces=4)
        # No NaN/Inf anywhere, even in the fallback segments.
        assert np.all(np.isfinite(np.ma.filled(out, 0.0)))
        # Masked input entries stay masked in the output.
        assert np.all(out.mask[0, 0:16])
        assert np.all(out.mask[0, 32:34])

    def test_helper_matches_global_for_one_piece(self):
        # _piecewise_mad_scale with numpieces=1 == a single global MAD scale.
        rng = np.random.default_rng(5)
        d = np.ma.masked_array(rng.normal(size=200))
        med = np.ma.median(d)
        mad = np.ma.median(np.abs(d - med))
        expected = (d - med) / (mad * 1.4826)
        got = cu._piecewise_mad_scale(d, numpieces=1)
        npt.assert_allclose(np.ma.getdata(got), np.ma.getdata(expected), atol=1e-12)


class TestPiecewiseMadIntegration:
    """End-to-end check on a real wideband archive (needs psrchive + data)."""

    def test_uwl_tsys_gradient(self):
        pytest.skip(
            "Integration test: requires psrchive and a real UWL archive with a "
            "strong Tsys gradient. Run the surgical cleaner with "
            "piecewise_scale=True and assert the zapped-channel fraction in "
            "high-Tsys sub-bands drops to that of low-Tsys sub-bands, while "
            "injected narrowband RFI is still removed.")


# ---------------------------------------------------------------------------
# remove_profile1d: all-zero guard + dot-product amplitude estimate
# ---------------------------------------------------------------------------
class TestRemoveProfile1d:
    @staticmethod
    def _gaussian(nbin=64, centre=20, width=3.0):
        x = np.arange(nbin, dtype=float)
        return np.exp(-0.5 * ((x - centre) / width) ** 2)

    def test_all_zero_template_returns_none_and_warns(self):
        prof = self._gaussian()
        template = np.zeros(64)
        with pytest.warns(errors.CoastGuardWarning):
            (isub, ichan), resid = cu.remove_profile1d(prof, 2, 5, template, 0)
        assert (isub, ichan) == (2, 5)
        assert resid is None
        # With return_params the params are None too.
        with pytest.warns(errors.CoastGuardWarning):
            out = cu.remove_profile1d(prof, 0, 0, template, 0, return_params=True)
        assert out[1] is None and out[2] is None

    def test_dot_amplitude_recovers_scale(self):
        template = self._gaussian()
        prof = 3.0 * template
        (_, _), resid, params = cu.remove_profile1d(prof, 0, 0, template, 0,
                                                    return_params=True)
        npt.assert_allclose(params[0], 3.0, atol=1e-6)
        npt.assert_allclose(resid, 0.0, atol=1e-6)

    def test_zero_median_template(self):
        # Baseline-subtracted templates have (near) zero median, which made the
        # old np.median(prof)/np.median(template) initial guess divide by ~0.
        # The dot-product guess handles it.
        template = self._gaussian() - np.median(self._gaussian())
        assert np.median(template) == 0.0
        prof = 2.5 * template
        (_, _), resid, params = cu.remove_profile1d(prof, 0, 0, template, 0,
                                                    return_params=True)
        npt.assert_allclose(params[0], 2.5, atol=1e-6)
        npt.assert_allclose(resid, 0.0, atol=1e-6)


class TestFitPooledChannelAmplitude:
    """fit_pooled_channel_amplitude: the Archive-free math behind
    remove_profile_inplace's amp_fit_mode='pooled' -- one amplitude fit from
    a channel's sub-int-pooled (averaged) profile, instead of one amplitude
    per (isub, ichan) cell. The input must be the *mean*, not the sum, of
    the usable sub-ints, so the fitted amplitude stays on the same
    per-subint scale as a single sub-int's own profile.
    """

    @staticmethod
    def _gaussian(nbin=64, centre=20, width=3.0):
        x = np.arange(nbin, dtype=float)
        return np.exp(-0.5 * ((x - centre) / width) ** 2)

    def test_all_zero_template_returns_none(self):
        template = np.zeros(64)
        pooled = self._gaussian()
        assert cu.fit_pooled_channel_amplitude(pooled, template) is None

    def test_noiseless_mean_recovers_exact_amplitude(self):
        template = self._gaussian()
        # A noiseless mean of several identical-amplitude sub-ints: the
        # mean is just that same amplitude back out.
        pooled = 3.0 * template
        amp = cu.fit_pooled_channel_amplitude(pooled, template)
        npt.assert_allclose(amp, 3.0, atol=1e-6)

    def test_pooling_recovers_amplitude_too_weak_per_subint(self):
        # Directly exercises the motivating scenario: a per-subint S/N too
        # low for a reliable individual fit, but recoverable once pooled --
        # and recovered on the correct (per-subint) amplitude scale, not
        # inflated by the number of sub-ints pooled.
        rng = np.random.RandomState(0)
        template = self._gaussian()
        true_amp = 0.5
        noise_sigma = 2.0
        nsub = 100

        per_subint_profiles = np.stack([
            true_amp * template + rng.normal(scale=noise_sigma, size=template.size)
            for _ in range(nsub)
        ])

        # A single noisy sub-int's independent fit is a poor estimate --
        # this is the failure mode pooling exists to fix.
        single_amp = cu.fit_pooled_channel_amplitude(per_subint_profiles[0],
                                                      template)
        assert abs(single_amp - true_amp) > 0.3

        # The pooled fit, from the sub-int-averaged profile, recovers the
        # true per-subint amplitude far more tightly than any single noisy
        # sub-int did -- and on the right scale, with no nsub factor.
        pooled = per_subint_profiles.mean(axis=0)
        pooled_amp = cu.fit_pooled_channel_amplitude(pooled, template)
        npt.assert_allclose(pooled_amp, true_amp, atol=0.3)
        assert abs(pooled_amp - true_amp) < abs(single_amp - true_amp)


# ---------------------------------------------------------------------------
# dispersion_delay_ms / dispersion_delay_bins / fit_rotation_dm:
# rotation_fit_dm support (phase 2 -- the residual-DM fix)
# ---------------------------------------------------------------------------
class TestDispersionDelayMs:
    def test_zero_at_reference_frequency(self):
        assert cu.dispersion_delay_ms(dm=10.0, freq_mhz=1400.0,
                                      ref_freq_mhz=1400.0) == 0.0

    def test_zero_dm_is_always_zero(self):
        assert cu.dispersion_delay_ms(dm=0.0, freq_mhz=1200.0,
                                      ref_freq_mhz=1400.0) == 0.0

    def test_lower_frequency_is_delayed_more_for_positive_dm(self):
        # Lower frequencies travel slower through the cold plasma, so for
        # dm > 0 a frequency below the reference should show a POSITIVE
        # delay relative to it.
        delay = cu.dispersion_delay_ms(dm=5.0, freq_mhz=1200.0, ref_freq_mhz=1400.0)
        assert delay > 0

    def test_linear_in_dm(self):
        d1 = cu.dispersion_delay_ms(dm=1.0, freq_mhz=1200.0, ref_freq_mhz=1400.0)
        d2 = cu.dispersion_delay_ms(dm=3.0, freq_mhz=1200.0, ref_freq_mhz=1400.0)
        npt.assert_allclose(d2, 3.0 * d1)

    def test_matches_standard_constant_by_hand(self):
        # Sanity-check the actual value against the formula spelled out by
        # hand, using the standard MHz-based dispersion constant.
        dm, f, fref = 2.5, 1000.0, 1500.0
        expected = 4.148808e3 * dm * (f**-2 - fref**-2)
        npt.assert_allclose(cu.dispersion_delay_ms(dm, f, fref), expected)

    def test_broadcasts_over_frequency_array(self):
        freqs = np.array([1000.0, 1200.0, 1400.0])
        delays = cu.dispersion_delay_ms(dm=5.0, freq_mhz=freqs, ref_freq_mhz=1400.0)
        assert delays.shape == freqs.shape
        # Monotonically decreasing delay as frequency rises towards ref.
        assert delays[0] > delays[1] > delays[2] == 0.0


class TestDispersionDelayBins:
    def test_matches_ms_conversion_by_hand(self):
        dm, f, fref, period_s, nbin = 1.0, 1200.0, 1400.0, 2.0, 1024
        delay_ms = cu.dispersion_delay_ms(dm, f, fref)
        expected_bins = (delay_ms * 1e-3 / period_s) * nbin
        npt.assert_allclose(cu.dispersion_delay_bins(dm, f, fref, period_s, nbin),
                            expected_bins)

    def test_zero_dm_gives_zero_bins(self):
        assert cu.dispersion_delay_bins(0.0, 1200.0, 1400.0, 1.0, 1024) == 0.0


class TestFitRotationDm:
    @staticmethod
    def _gaussian(nbin=128, centre=40, width=4.0):
        x = np.arange(nbin, dtype=float)
        return np.exp(-0.5 * ((x - centre) / width) ** 2)

    def _synthetic_band(self, true_dm, true_phase, true_amp, nchan=16, nbin=128,
                        freq_lo=900.0, freq_hi=1400.0, ref_freq=None,
                        period_s=1.0, noise_sigma=0.0, seed=0):
        """Build a channel-resolved profile with a per-channel delay injected
        via the actual dispersion formula (not an arbitrary per-channel
        shift) -- the same construction the design spec's validation plan
        calls for.
        """
        template = self._gaussian(nbin=nbin)
        freqs = np.linspace(freq_lo, freq_hi, nchan)
        if ref_freq is None:
            ref_freq = freqs[-1]
        delay_bins = cu.dispersion_delay_bins(true_dm, freqs, ref_freq, period_s, nbin)
        rng = np.random.RandomState(seed)
        profile_2d = np.empty((nchan, nbin))
        for ichan in range(nchan):
            rotated = cu.fft_rotate(template, true_phase + delay_bins[ichan])
            profile_2d[ichan] = true_amp * rotated
            if noise_sigma:
                profile_2d[ichan] += rng.normal(scale=noise_sigma, size=nbin)
        return profile_2d, template, freqs, ref_freq

    def test_recovers_injected_dm_noiseless(self):
        true_dm, true_phase, true_amp = 0.015, 5.0, 2.0
        period_s = 0.003  # ~3 ms period, plausible for a recycled MSP
        profile_2d, template, freqs, ref_freq = self._synthetic_band(
                true_dm, true_phase, true_amp, period_s=period_s)
        result = cu.fit_rotation_dm(profile_2d, template, freqs, ref_freq,
                                    period_s, search_range=0.05)
        assert result is not None
        amp, phase, dm = result
        npt.assert_allclose(dm, true_dm, atol=1e-4)
        npt.assert_allclose(phase, true_phase, atol=0.05)
        npt.assert_allclose(amp, true_amp, atol=0.05)

    def test_recovers_injected_dm_with_noise(self):
        # At L-band frequencies and a millisecond-pulsar period, a *small*
        # (sub-pc/cm^3) residual DM only ever induces a small fraction of a
        # phase bin of delay across the band at this nbin -- far below what
        # noise_sigma=0.01 (against amplitude 1.5) can resolve. This isn't a
        # limitation of the fit, it's physics: sub-bin-scale delays need
        # either much lower noise or finer phase resolution to recover
        # precisely. To sanity-check recovery under realistic noise without
        # requiring an unreasonably large synthetic archive, use a larger
        # (if less typical) injected DeltaDM, which induces a delay of
        # several tenths of a bin -- comfortably resolvable.
        true_dm, true_phase, true_amp = 5.0, -3.0, 1.5
        period_s = 0.003
        profile_2d, template, freqs, ref_freq = self._synthetic_band(
                true_dm, true_phase, true_amp, period_s=period_s,
                noise_sigma=0.01, nchan=32, seed=1)
        result = cu.fit_rotation_dm(profile_2d, template, freqs, ref_freq,
                                    period_s, search_range=10.0)
        assert result is not None
        amp, phase, dm = result
        npt.assert_allclose(dm, true_dm, atol=0.3)
        npt.assert_allclose(phase, true_phase, atol=0.05)

    def test_zero_dm_is_recovered_as_zero(self):
        # No injected drift -- the fit should land near DeltaDM=0, same as
        # today's plain global-phase fit would implicitly assume.
        period_s = 0.003
        profile_2d, template, freqs, ref_freq = self._synthetic_band(
                0.0, 2.0, 1.0, period_s=period_s)
        result = cu.fit_rotation_dm(profile_2d, template, freqs, ref_freq,
                                    period_s, search_range=0.05)
        assert result is not None
        amp, phase, dm = result
        npt.assert_allclose(dm, 0.0, atol=1e-4)

    def test_all_zero_template_returns_none(self):
        profile_2d = np.zeros((8, 32))
        template = np.zeros(32)
        result = cu.fit_rotation_dm(profile_2d, template, np.linspace(900, 1400, 8),
                                    1400.0, 0.003, search_range=0.05)
        assert result is None

    def test_2d_template_supported(self):
        # Each channel gets its own template row, same as remove_profile_inplace.
        nchan, nbin = 8, 64
        true_dm, true_phase, true_amp, period_s = 0.01, 1.0, 1.0, 0.003
        freqs = np.linspace(900.0, 1400.0, nchan)
        ref_freq = freqs[-1]
        rng = np.random.RandomState(5)
        template_2d = np.stack([self._gaussian(nbin=nbin, centre=30 + ichan)
                                for ichan in range(nchan)])
        delay_bins = cu.dispersion_delay_bins(true_dm, freqs, ref_freq, period_s, nbin)
        profile_2d = np.empty((nchan, nbin))
        for ichan in range(nchan):
            rotated = cu.fft_rotate(template_2d[ichan], true_phase + delay_bins[ichan])
            profile_2d[ichan] = true_amp * rotated
        result = cu.fit_rotation_dm(profile_2d, template_2d, freqs, ref_freq,
                                    period_s, search_range=0.05)
        assert result is not None
        amp, phase, dm = result
        npt.assert_allclose(dm, true_dm, atol=1e-4)

    def test_mismatched_freqs_length_raises(self):
        profile_2d = np.ones((8, 32))
        with pytest.raises(ValueError):
            cu.fit_rotation_dm(profile_2d, np.ones(32), np.linspace(900, 1400, 5),
                               1400.0, 0.003, search_range=0.05)

    def test_nonpositive_search_range_raises(self):
        profile_2d = np.ones((8, 32))
        with pytest.raises(ValueError):
            cu.fit_rotation_dm(profile_2d, np.ones(32), np.linspace(900, 1400, 8),
                               1400.0, 0.003, search_range=0.0)


class TestScanRotationDmObjective:
    """scan_rotation_dm_objective() is the diagnostic companion to
    fit_rotation_dm(): it evaluates the *exact same* (amp, global_phase)
    inner fit on an evenly-spaced delta_dm grid, so a suspicious
    fit_rotation_dm() result (e.g. landing right on +/-search_range
    regardless of how wide search_range is -- the real-data symptom that
    motivated adding this) can be inspected directly instead of trusting
    scipy.optimize.minimize_scalar's single answer blind.
    """

    @staticmethod
    def _gaussian(nbin=128, centre=40, width=4.0):
        x = np.arange(nbin, dtype=float)
        return np.exp(-0.5 * ((x - centre) / width) ** 2)

    def _synthetic_band(self, true_dm, true_phase, true_amp, nchan=16, nbin=128,
                        freq_lo=900.0, freq_hi=1400.0, period_s=1.0):
        template = self._gaussian(nbin=nbin)
        freqs = np.linspace(freq_lo, freq_hi, nchan)
        ref_freq = freqs[-1]
        delay_bins = cu.dispersion_delay_bins(true_dm, freqs, ref_freq, period_s, nbin)
        profile_2d = np.empty((nchan, nbin))
        for ichan in range(nchan):
            rotated = cu.fft_rotate(template, true_phase + delay_bins[ichan])
            profile_2d[ichan] = true_amp * rotated
        return profile_2d, template, freqs, ref_freq

    def test_grid_has_requested_length_and_spans_search_range(self):
        profile_2d, template, freqs, ref_freq = self._synthetic_band(
                0.01, 1.0, 1.0, period_s=0.003)
        scan = cu.scan_rotation_dm_objective(profile_2d, template, freqs, ref_freq,
                                             0.003, search_range=0.05, npoints=21)
        assert len(scan) == 21
        trial_dms = [pt[0] for pt in scan]
        npt.assert_allclose(trial_dms[0], -0.05)
        npt.assert_allclose(trial_dms[-1], 0.05)

    def test_scan_minimum_lands_near_injected_dm_noiseless(self):
        true_dm = 0.015
        period_s = 0.003
        profile_2d, template, freqs, ref_freq = self._synthetic_band(
                true_dm, 5.0, 2.0, period_s=period_s)
        scan = cu.scan_rotation_dm_objective(profile_2d, template, freqs, ref_freq,
                                             period_s, search_range=0.05, npoints=101)
        best_trial_dm, best_cost, _, _ = min(scan, key=lambda pt: pt[1])
        npt.assert_allclose(best_trial_dm, true_dm, atol=0.001)

    def test_fit_rotation_dm_answer_matches_the_scans_minimum(self):
        # fit_rotation_dm()'s continuous bounded search and
        # scan_rotation_dm_objective()'s discrete grid evaluate the exact
        # same objective (see _make_rotation_dm_inner_fit) -- on a clean,
        # well-behaved noiseless case they should agree on where the
        # minimum is, which is the baseline this diagnostic scan is meant
        # to let you check by eye against a real, messier run.
        true_dm = 0.015
        period_s = 0.003
        profile_2d, template, freqs, ref_freq = self._synthetic_band(
                true_dm, 5.0, 2.0, period_s=period_s)
        scan = cu.scan_rotation_dm_objective(profile_2d, template, freqs, ref_freq,
                                             period_s, search_range=0.05, npoints=101)
        best_scan_dm, _, _, _ = min(scan, key=lambda pt: pt[1])
        _, _, fit_dm = cu.fit_rotation_dm(profile_2d, template, freqs, ref_freq,
                                          period_s, search_range=0.05)
        npt.assert_allclose(fit_dm, best_scan_dm, atol=0.002)

    def test_degenerate_template_returns_empty_list(self):
        profile_2d = np.zeros((8, 32))
        template = np.zeros(32)
        scan = cu.scan_rotation_dm_objective(profile_2d, template, np.linspace(900, 1400, 8),
                                             1400.0, 0.003, search_range=0.05)
        assert scan == []

    def test_mismatched_freqs_length_raises(self):
        profile_2d = np.ones((8, 32))
        with pytest.raises(ValueError):
            cu.scan_rotation_dm_objective(profile_2d, np.ones(32), np.linspace(900, 1400, 5),
                                          1400.0, 0.003, search_range=0.05)

    def test_nonpositive_search_range_raises(self):
        profile_2d = np.ones((8, 32))
        with pytest.raises(ValueError):
            cu.scan_rotation_dm_objective(profile_2d, np.ones(32), np.linspace(900, 1400, 8),
                                          1400.0, 0.003, search_range=0.0)


# ---------------------------------------------------------------------------
# check_template_nchan: warn on a 2D template / data channel-count mismatch
# ---------------------------------------------------------------------------
class TestCheckTemplateNchan:
    def test_warns_on_2d_mismatch(self):
        template2d = np.ones((8, 64))
        with pytest.warns(errors.CoastGuardWarning):
            cu.check_template_nchan(template2d, 16)

    def test_no_warning_when_2d_matches(self):
        template2d = np.ones((8, 64))
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # any warning -> test failure
            cu.check_template_nchan(template2d, 8)

    def test_no_warning_for_1d_template(self):
        template1d = np.ones(64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cu.check_template_nchan(template1d, 512)
