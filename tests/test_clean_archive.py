"""Unit tests for clean_archive.py's pure-Python helpers.

clean_archive.py imports ``psrchive`` at module scope (stubbed by
conftest.py) and its cleaner-invocation functions (apply_rcvrstd_cleaner,
apply_surgical_cleaner, apply_hotbins_cleaner, apply_bandwagon_cleaner) all
need a live Archive object, so they are integration-test scope, not unit
tested here. _parse_phase_fraction_pairs is pure Python and testable in
isolation.
"""
import pytest

import clean_archive as ca


class TestParsePhaseFractionPairs:
    def test_single_pair(self):
        assert ca._parse_phase_fraction_pairs('0.1:0.2') == [(0.1, 0.2)]

    def test_multiple_pairs(self):
        assert ca._parse_phase_fraction_pairs('0.1:0.2;0.5:0.6') == \
            [(0.1, 0.2), (0.5, 0.6)]

    def test_rejects_lo_greater_than_hi(self):
        with pytest.raises(ValueError):
            ca._parse_phase_fraction_pairs('0.6:0.1')

    def test_rejects_lo_equal_hi(self):
        with pytest.raises(ValueError):
            ca._parse_phase_fraction_pairs('0.5:0.5')

    def test_rejects_out_of_0_1_range(self):
        with pytest.raises(ValueError):
            ca._parse_phase_fraction_pairs('-0.1:0.5')
        with pytest.raises(ValueError):
            ca._parse_phase_fraction_pairs('0.5:1.1')
