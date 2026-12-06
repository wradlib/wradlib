#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# Copyright (c) 2011-2023, wradlib developers.
# Distributed under the MIT License. See LICENSE.txt for more info.

from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr

from wradlib import qual


def test_get_bb_ratio():
    heights = np.array(
        [[1100, 1100], [1100, 1100], [1100, 1100], [1100, 1100]], dtype=np.float64
    )
    widths = np.array([[50, 50], [50, 50], [50, 50], [50, 50]], dtype=np.float64)
    quality = np.array([[1, 1], [1, 1], [1, 0], [0, 1]], dtype=np.float64)
    z = np.array(
        [
            [[1075, 1100, 1125, 900], [1000, 1090, 1110, 1300]],
            [[1075, 1100, 1125, 900], [1000, 1090, 1110, 1300]],
            [[1075, 1100, 1125, 900], [1000, 1090, 1110, 1300]],
            [[1075, 1100, 1125, 900], [1000, 1090, 1110, 1300]],
        ],
        dtype=np.float64,
    )
    ratio_out = np.array(
        [
            [[0.0, 0.5, 1.0, -3.5], [-1.5, 0.3, 0.7, 4.5]],
            [[0.0, 0.5, 1.0, -3.5], [-1.5, 0.3, 0.7, 4.5]],
            [[0.0, 0.5, 1.0, -3.5], [-1.5, 0.3, 0.7, 4.5]],
            [[0.0, 0.5, 1.0, -3.5], [-1.5, 0.3, 0.7, 4.5]],
        ]
    )
    index_out = np.array([[True, True], [True, True], [True, False], [False, True]])
    ratio, index = qual.get_bb_ratio(heights, widths, quality, z)
    np.testing.assert_array_equal(ratio, ratio_out)
    np.testing.assert_array_equal(index, index_out)


def test_pulse_volume():
    vol_out = np.array(
        [
            0.00000000e00,
            2.39258109e06,
            9.57032436e06,
            2.15332298e07,
            3.82812974e07,
            5.98145272e07,
            8.61329192e07,
            1.17236473e08,
            1.53125190e08,
            1.93799068e08,
        ]
    )
    np.testing.assert_allclose(
        qual.pulse_volume(np.arange(0.0, 100000.0, 10000.0), 100.0, 1.0), vol_out
    )


@pytest.fixture
def bb_data():
    @dataclass(init=False, repr=False, eq=False)
    class TestBeamBlockFrac:
        NBINS = 50
        NARR = NBINS * 2 + 1
        start = 250
        end = 5000
        beam = 50

        beamheight = np.linspace(start, end, num=NARR)
        beamradius = np.ones(NARR) * beam
        terrainheight = np.linspace(start - beam, end + beam, num=NARR)
        ones = np.ones(int((NARR - 1) / 2))
        sample_pbb = np.array(
            [[0.1, 0.2, 0.3, 0.1, 0.2, 0.4, 0.1], [0.1, 0.2, 0.3, 0.1, 0.2, 0.4, 0.1]]
        )
        sample_cbb = np.array(
            [[0.1, 0.2, 0.3, 0.3, 0.3, 0.4, 0.4], [0.1, 0.2, 0.3, 0.3, 0.3, 0.4, 0.4]]
        )

    yield TestBeamBlockFrac


def test_beam_block_frac(bb_data):
    """
    terrainheight increases linear through ascending beam with constant
    beamwidth so lower half and reversed upper half elements of pbb array
    add up to one.
    test for equality with ones-array

    """
    pbb = qual.beam_block_frac(
        bb_data.terrainheight, bb_data.beamheight, bb_data.beamradius
    )
    arr = pbb[0 : bb_data.NBINS] + pbb[-1 : bb_data.NBINS : -1]
    assert np.allclose(arr, bb_data.ones)


def test_cum_beam_block_frac(bb_data):
    """
    Test whether local maxima BEFORE the absolute maximum along a beam
    are correctly dealt with.

    """
    cbb = qual.cum_beam_block_frac(bb_data.sample_pbb)
    assert np.allclose(cbb, bb_data.sample_cbb)


def test_cum_beam_block_frac_all_nan_beam():
    pbb = np.array([[0.1, 0.5, 0.2], [np.nan, np.nan, np.nan]])
    cbb = qual.cum_beam_block_frac(pbb)
    np.testing.assert_allclose(cbb[0], [0.1, 0.5, 0.5])
    assert np.isnan(cbb[1]).all()


def test_estimate_snr_numpy():
    dbz = np.array([20.0, 30.0, 40.0])
    rng = np.array([1000.0, 10000.0, 50000.0])  # m
    noise_level = 5.0
    gas_att = 0.01  # dB/km

    rng_km = rng * 0.001
    expected = dbz - 20.0 * np.log10(rng_km) - noise_level - gas_att * rng_km

    result = qual.estimate_snr(
        dbz,
        rng=rng,
        noise_level=noise_level,
        gas_att=gas_att,
    )

    np.testing.assert_array_equal(result, expected)


def test_estimate_snr_numpy_scalar():
    dbz = 30.0
    rng = 1000.0  # 1 km
    noise_level = 5.0
    gas_att = 0.1

    # 20*log10(1 km) = 0
    expected = 30.0 - 0.0 - 5.0 - 0.1 * 1.0

    result = qual.estimate_snr(
        dbz,
        rng=rng,
        noise_level=noise_level,
        gas_att=gas_att,
    )

    assert result == expected


def test_estimate_snr_xarray():
    dbz = xr.DataArray(
        [[20.0, 30.0, 40.0]],
        dims=(
            "azimuth",
            "range",
        ),
        coords={"range": [1000.0, 10000.0, 50000.0]},
    )

    rng = dbz.range.values
    noise_level = 5.0
    gas_att = 0.01

    result = qual._estimate_snr_xarray(
        dbz,
        noise_level=noise_level,
        gas_att=gas_att,
    )

    rng_km = rng * 0.001
    expected = dbz.values - 20.0 * np.log10(rng_km) - noise_level - gas_att * rng_km

    assert isinstance(result, xr.DataArray)
    assert result.dims == dbz.dims
    assert result.coords.keys() == dbz.coords.keys()
    np.testing.assert_equal(result.values, expected)
