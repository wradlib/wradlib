#!/usr/bin/env python
# Copyright (c) 2011-2023, wradlib developers.
# Distributed under the MIT License. See LICENSE.txt for more info.

from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr
from xradar.model import sweep_vars_mapping

from wradlib import trafo, zr
from wradlib.tests import requires_dask


@pytest.fixture
def zr_data():
    @dataclass(init=False, repr=False, eq=False)
    class TestZRConversion:
        img = np.zeros((5, 11), dtype=np.float32)
        img[0:1, 1:3] = 11.0  # precip field
        img[0:1, 6:9] = 45.0
        img[2:3, 1:3] = 38.0
        img[2:3, 6:9] = 2.0
        img[3:4, 1:7] = 5.0

        img = np.stack([img, img * 1.1, img * 1.2], axis=0)

        img_arr = xr.DataArray(
            img.copy(),
            dims=("time", "azimuth", "range"),
            coords={
                "time": np.arange(img.shape[0]),
                "azimuth": np.arange(img.shape[1]),
                "range": np.arange(img.shape[2]),
                "sweep_mode": "azimuth_surveillance",
            },
            name="reflectivity",
        )

    yield TestZRConversion


def test_z_to_r():
    assert zr.z_to_r(trafo.idecibel(10.0)) == 0.1537645610180688


def test_z_to_r_xarray(zr_data):
    arr = zr_data.img_arr.copy(deep=True)
    out = arr.wrl.trafo.idecibel().wrl.zr.z_to_r()
    wanted = np.array(
        [
            0.036463,
            0.177565,
            0.177565,
            0.036463,
            0.036463,
            0.036463,
            23.678614,
            23.678614,
            23.678614,
            0.036463,
            0.036463,
        ],
        dtype="float32",
    )
    np.testing.assert_array_almost_equal(out[0][0].values, wanted)


def test_r_to_z():
    assert zr.r_to_z(0.15) == 9.611164492610417


def test_r_to_z_xarray(zr_data):
    arr = zr_data.img_arr.copy(deep=True)
    out = arr.wrl.trafo.idecibel().wrl.zr.z_to_r().wrl.zr.r_to_z().wrl.trafo.decibel()
    wanted = zr_data.img[0][0]
    np.testing.assert_array_almost_equal(out[0][0].values, wanted)


@pytest.mark.parametrize("fn, name", [(zr.z_to_r, "RATE"), (zr.r_to_z, "ZH")])
@pytest.mark.parametrize("dims", [("time", "station"), ("range", "azimuth")])
@pytest.mark.parametrize(
    "lazy",
    [False, pytest.param(True, marks=requires_dask)],
    ids=["numpy", "dask"],
)
def test_zr_xarray_dimensions(fn, name, dims, lazy):
    values = np.array([[0.0, 2.0, 8.0], [18.0, 32.0, np.nan]])
    data = xr.DataArray(
        values, dims=dims, coords={dims[0]: [1, 2], dims[1]: [10, 20, 30]}
    )
    expected = data.copy(data=fn(values, a=2.0, b=2.0))
    expected.name = name
    expected.attrs = sweep_vars_mapping[name]
    if lazy:
        data = data.chunk({dims[0]: 1})

    result = fn(data, a=2.0, b=2.0)

    assert result.chunks == data.chunks
    xr.testing.assert_identical(result.compute(), expected)


def test_z_to_r_enhanced(zr_data):
    res_rr, res_si = zr.z_to_r_enhanced(trafo.idecibel(zr_data.img), polar=True)
    res_rr2, res_si2 = zr.z_to_r_enhanced(trafo.idecibel(zr_data.img[0]), polar=True)

    rr = np.array(
        [
            [
                3.64633237e-02,
                1.77564547e-01,
                1.77564547e-01,
                3.17838962e-02,
                3.17838962e-02,
                1.62407903e-02,
                2.37427600e01,
                2.37427600e01,
                2.37427600e01,
                1.62407903e-02,
                3.17838962e-02,
            ],
            [
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                3.17838962e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                3.17838962e-02,
            ],
            [
                1.62407903e-02,
                8.64681611e00,
                8.64681611e00,
                1.62407903e-02,
                3.17838962e-02,
                3.17838962e-02,
                4.41635812e-02,
                4.41635812e-02,
                4.41635812e-02,
                3.17838962e-02,
                3.17838962e-02,
            ],
            [
                1.62407903e-02,
                3.69615367e-02,
                3.69615367e-02,
                3.69615367e-02,
                7.23352513e-02,
                7.23352513e-02,
                7.23352513e-02,
                3.17838962e-02,
                3.17838962e-02,
                3.17838962e-02,
                3.17838962e-02,
            ],
            [
                3.64633237e-02,
                3.64633237e-02,
                3.64633237e-02,
                3.17838962e-02,
                3.17838962e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                3.17838962e-02,
            ],
        ]
    )
    si = np.array(
        [
            [
                4.71428575,
                4.58333337,
                4.58333337,
                2.75000002,
                0.0,
                11.25000003,
                -1.0,
                -1.0,
                -1.0,
                11.25000003,
                0.0,
            ],
            [
                13.99999989,
                12.2499999,
                12.2499999,
                8.1666666,
                0.0,
                7.83333337,
                11.75000005,
                11.75000005,
                11.75000005,
                7.83333337,
                0.0,
            ],
            [
                16.28571408,
                -1.0,
                -1.0,
                9.91666655,
                1.25000001,
                1.41666669,
                1.75000004,
                1.50000004,
                0.83333337,
                0.50000002,
                0.0,
            ],
            [
                11.57142844,
                9.91666655,
                10.33333322,
                7.99999994,
                2.50000003,
                2.50000003,
                2.25000003,
                1.41666669,
                0.50000002,
                0.33333335,
                0.0,
            ],
            [
                4.57142861,
                4.00000004,
                4.00000004,
                3.08333336,
                1.25000001,
                8.75000003,
                12.50000004,
                12.08333337,
                11.25000003,
                7.50000002,
                0.0,
            ],
        ]
    )

    np.testing.assert_almost_equal(si, res_si[0], decimal=6)
    np.testing.assert_array_almost_equal(rr, res_rr[0], decimal=6)
    np.testing.assert_almost_equal(si, res_si2, decimal=6)
    np.testing.assert_array_almost_equal(rr, res_rr2, decimal=6)


def test_z_to_r_enhanced_cartesian():
    dbz = np.full((4, 4), 10.0)
    dbz[0, 1] = 20.0
    _, si = zr.z_to_r_enhanced(trafo.idecibel(dbz), polar=False)
    # corner: 2 + 2 differences, edge: 4 + 3, inner: 6 + 6
    np.testing.assert_allclose(si[0, 0], 20.0 / 4)
    np.testing.assert_allclose(si[0, 1], 30.0 / 7)
    np.testing.assert_allclose(si[1, 1], 30.0 / 12)
    np.testing.assert_allclose(si[3, 3], 0.0)


def test_z_to_r_enhanced_xarray(zr_data):
    arr = zr_data.img_arr.copy(deep=True)
    res_rr, res_si = arr.wrl.trafo.idecibel().wrl.zr.z_to_r_enhanced(polar=True)
    res_rr2, res_si2 = (
        arr.isel(time=0).wrl.trafo.idecibel().wrl.zr.z_to_r_enhanced(polar=True)
    )

    rr = np.array(
        [
            [
                3.64633237e-02,
                1.77564547e-01,
                1.77564547e-01,
                3.17838962e-02,
                3.17838962e-02,
                1.62407903e-02,
                2.37427600e01,
                2.37427600e01,
                2.37427600e01,
                1.62407903e-02,
                3.17838962e-02,
            ],
            [
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                3.17838962e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                3.17838962e-02,
            ],
            [
                1.62407903e-02,
                8.64681611e00,
                8.64681611e00,
                1.62407903e-02,
                3.17838962e-02,
                3.17838962e-02,
                4.41635812e-02,
                4.41635812e-02,
                4.41635812e-02,
                3.17838962e-02,
                3.17838962e-02,
            ],
            [
                1.62407903e-02,
                3.69615367e-02,
                3.69615367e-02,
                3.69615367e-02,
                7.23352513e-02,
                7.23352513e-02,
                7.23352513e-02,
                3.17838962e-02,
                3.17838962e-02,
                3.17838962e-02,
                3.17838962e-02,
            ],
            [
                3.64633237e-02,
                3.64633237e-02,
                3.64633237e-02,
                3.17838962e-02,
                3.17838962e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                1.62407903e-02,
                3.17838962e-02,
            ],
        ]
    )
    si = np.array(
        [
            [
                4.71428575,
                4.58333337,
                4.58333337,
                2.75000002,
                0.0,
                11.25000003,
                -1.0,
                -1.0,
                -1.0,
                11.25000003,
                0.0,
            ],
            [
                13.99999989,
                12.2499999,
                12.2499999,
                8.1666666,
                0.0,
                7.83333337,
                11.75000005,
                11.75000005,
                11.75000005,
                7.83333337,
                0.0,
            ],
            [
                16.28571408,
                -1.0,
                -1.0,
                9.91666655,
                1.25000001,
                1.41666669,
                1.75000004,
                1.50000004,
                0.83333337,
                0.50000002,
                0.0,
            ],
            [
                11.57142844,
                9.91666655,
                10.33333322,
                7.99999994,
                2.50000003,
                2.50000003,
                2.25000003,
                1.41666669,
                0.50000002,
                0.33333335,
                0.0,
            ],
            [
                4.57142861,
                4.00000004,
                4.00000004,
                3.08333336,
                1.25000001,
                8.75000003,
                12.50000004,
                12.08333337,
                11.25000003,
                7.50000002,
                0.0,
            ],
        ]
    )

    np.testing.assert_almost_equal(si, res_si[0].values, decimal=6)
    np.testing.assert_array_almost_equal(rr, res_rr[0].values, decimal=6)
    np.testing.assert_almost_equal(si, res_si2.values, decimal=6)
    np.testing.assert_array_almost_equal(rr, res_rr2.values, decimal=6)
