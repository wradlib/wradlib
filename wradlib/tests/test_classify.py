#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# Copyright (c) 2011-2025, wradlib developers.
# Distributed under the MIT License. See LICENSE.txt for more info.

import warnings
from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr

from wradlib import classify, georef, io, ipol

from . import get_wradlib_data_file, requires_gdal, requires_h5py, requires_netcdf


def test_filter_gabella_a():
    filename = get_wradlib_data_file("misc/polar_dBZ_fbg.gz")
    data = np.loadtxt(filename)
    clutter = classify.filter_gabella_a(data, wsize=5, tr1=6.0)

    site = (47.875, 8.004, 1489.6)
    r = np.arange(0, 128000, 1000) + 500
    az = np.arange(0, 360, 1) + 0.5
    fbg = georef.create_xarray_dataarray(data, r=r, phi=az, site=site)

    clutterx = fbg.wrl.classify.filter_gabella_a(wsize=5, tr1=6.0)

    np.testing.assert_array_equal(clutterx.values, clutter)


def test_filter_window_distance():
    img = np.zeros((36, 10), dtype=np.float32)
    img[2, 2] = 10  # isolated pixel
    img[5, 6:8] = 10  # line
    img[20, :] = 5  # spike
    img[9:12, 4:7] = 11  # precip field
    img[15:17, 5:7] = np.nan  # nans
    img_arr = xr.DataArray(
        img,
        dims=["azimuth", "range"],
        coords=[
            np.linspace(0, 360, 36, endpoint=False),
            np.linspace(0, 2500, 10, endpoint=False),
        ],
    )

    cl = img.copy()
    cl[img > 0] = True
    cl[img == 11] = False
    cl[np.isnan(img)] = False
    np.set_printoptions(precision=2)
    rscale = 250
    similar = classify.filter_window_distance(img, rscale, fsize=300, tr1=4)
    result = similar < 0.3
    np.set_printoptions(precision=3)
    assert (result == cl).all()

    similarx = img_arr.wrl.classify.filter_window_distance(fsize=300, tr1=4)
    resultx = similarx < 0.3
    assert (resultx.values == cl).all()


def test_filter_window_distance_nan_neighborhood():
    rscale = 250
    fsize = 300
    # create image with a block of NaNs larger than the window
    img = np.ones((36, 20), dtype=np.float64)
    img[10:14, 10:16] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        similar = classify.filter_window_distance(img, rscale, fsize=fsize, tr1=4)
    assert np.all(np.isnan(similar[10:14, 10:16]))


def test_filter_gabella():
    filename = get_wradlib_data_file("misc/polar_dBZ_fbg.gz")
    data = np.loadtxt(filename)
    clutter = classify.filter_gabella(
        data, wsize=5, thrsnorain=0.0, tr1=6.0, n_p=8, tr2=1.3
    )

    site = (47.875, 8.004, 1489.6)
    r = np.arange(0, 128000, 1000) + 500
    az = np.arange(0, 360, 1) + 0.5
    fbg = georef.create_xarray_dataarray(data, r=r, phi=az, site=site)

    clutterx = fbg.wrl.classify.filter_gabella(
        wsize=5, thrsnorain=0.0, tr1=6.0, n_p=8, tr2=1.3
    )

    np.testing.assert_array_equal(clutterx.values, clutter)


def test_histo_cut():
    filename = get_wradlib_data_file("misc/annual_rainfall_fbg.gz")
    yearsum = np.loadtxt(filename)
    clutter = classify.histo_cut(yearsum)

    site = (47.875, 8.004, 1489.6)
    r = np.arange(0, 128000, 1000) + 500
    az = np.arange(0, 360, 1) + 0.5
    fbg = georef.create_xarray_dataarray(yearsum, r=r, phi=az, site=site)
    clutterx = fbg.wrl.classify.histo_cut()

    np.testing.assert_array_equal(clutterx.values, clutter)


def _rain_accumulation():
    rain = np.random.default_rng(0).gamma(20, 40, (360, 100))
    rain[10, 10] = 1e4
    rain[20:22] = 1.0
    return rain


def test_histo_cut_missing_values():
    rain = _rain_accumulation()
    # missing bins must give the same result as if they were not there
    expected = np.zeros((360, 110), dtype=np.uint8)
    expected[:, :100] = classify.histo_cut(rain)
    assert expected[10, 10] == 1
    assert np.all(expected[20:22, :100] == 2)

    with_nan = np.full((360, 110), np.nan)
    with_nan[:, :100] = rain
    np.testing.assert_array_equal(classify.histo_cut(with_nan), expected)

    da = georef.create_xarray_dataarray(
        with_nan, r=np.arange(110) * 1000.0 + 500, phi=np.arange(360) + 0.5
    )
    np.testing.assert_array_equal(da.wrl.classify.histo_cut().values, expected)


def test_histo_cut_only_missing_values():
    mask = classify.histo_cut(np.full((36, 10), np.nan))
    np.testing.assert_array_equal(mask, np.zeros((36, 10), dtype=np.uint8))


def _synthetic_moments(shape=(36, 10)):
    rng = np.random.default_rng(0)
    return {
        "zdr": rng.normal(size=shape),
        "rho": rng.uniform(0.8, 1.0, size=shape),
        "phi": rng.normal(size=shape) * 20,
        "dop": rng.normal(size=shape),
        "map": rng.integers(0, 2, size=shape).astype(float),
        "dr": rng.normal(size=shape) - 15,
        "cpa": rng.uniform(size=shape),
    }


@pytest.mark.parametrize("name", ["zdr", "rho", "phi", "dop", "map", "dr", "cpa"])
def test_classify_echo_fuzzy_missing_moment(name):
    moments = _synthetic_moments()
    # a missing moment is the same as a moment which has no valid data
    all_nan = {**moments, name: np.full((36, 10), np.nan)}
    prob, mask = classify.classify_echo_fuzzy(all_nan)

    missing = {**moments, name: None}
    given = dict(missing)
    res_prob, res_mask = classify.classify_echo_fuzzy(missing)
    np.testing.assert_array_equal(res_prob, prob)
    np.testing.assert_array_equal(res_mask, mask)
    # the input is not modified
    assert missing.keys() == given.keys()
    assert all(missing[k] is given[k] for k in given)

    ds = xr.Dataset(
        {k: (["azimuth", "range"], v) for k, v in moments.items() if k != name}
    )
    mapping = {k: None if k == name else k for k in moments}
    probx, maskx = ds.wrl.classify.classify_echo_fuzzy(mapping)
    np.testing.assert_array_equal(probx.values, prob)
    np.testing.assert_array_equal(maskx.values, mask)


@pytest.mark.parametrize("static", [["map"], ["rho"], ["zdr", "phi", "dop"]])
def test_classify_echo_fuzzy_broadcast(static):
    sweeps = [_synthetic_moments(), _synthetic_moments()]
    sweeps[1] = {k: v if k in static else v[::-1].copy() for k, v in sweeps[1].items()}
    for sweep in sweeps:
        # all moments but the map are missing in this bin
        for name in ["zdr", "rho", "phi", "dop", "dr", "cpa"]:
            sweep[name][3, 3] = np.nan
    expected = [classify.classify_echo_fuzzy(sweep) for sweep in sweeps]

    moments = {
        k: v if k in static else np.stack([sweep[k] for sweep in sweeps])
        for k, v in sweeps[0].items()
    }
    prob, mask = classify.classify_echo_fuzzy(moments)
    np.testing.assert_array_equal(prob, np.stack([p for p, _ in expected]))
    np.testing.assert_array_equal(mask, np.stack([m for _, m in expected]))

    dims = ["time", "azimuth", "range"]
    ds = xr.Dataset({k: (dims[-v.ndim :], v) for k, v in moments.items()})
    probx, maskx = ds.wrl.classify.classify_echo_fuzzy({k: k for k in moments})
    np.testing.assert_array_equal(probx.transpose(*dims).values, prob)
    np.testing.assert_array_equal(maskx.transpose(*dims).values, mask)


@pytest.fixture()
def fuzzy_data():
    rhofile = get_wradlib_data_file("netcdf/TAG-20120801" "-140046-02-R.nc")
    phifile = get_wradlib_data_file("netcdf/TAG-20120801" "-140046-02-P.nc")
    dopfile = get_wradlib_data_file("netcdf/TAG-20120801" "-140046-02-V.nc")
    zdrfile = get_wradlib_data_file("netcdf/TAG-20120801" "-140046-02-D.nc")
    mapfile = get_wradlib_data_file("hdf5/TAG_cmap_sweeps" "_0204050607.hdf5")
    # We need to organize our data as a dictionary
    dat = {}
    dat["rho"], attrs_rho = io.read_edge_netcdf(rhofile)
    dat["phi"], attrs_phi = io.read_edge_netcdf(phifile)
    dat["dop"], attrs_dop = io.read_edge_netcdf(dopfile)
    dat["zdr"], attrs_zdr = io.read_edge_netcdf(zdrfile)
    dat["map"] = io.from_hdf5(mapfile)[0][0]

    datx = {k: (["azimuth", "range"], v) for k, v in dat.items()}
    az, rng = dat["rho"].shape
    swp = xr.Dataset(datx, coords={"azimuth": np.arange(az), "range": np.arange(rng)})
    swp = swp.assign_coords(
        dict(
            longitude=7,
            latitude=53,
            altitude=0,
            elevation=1,
            sweep_mode="azimuth_surveillance",
        )
    )
    yield dat, swp


@requires_netcdf
@requires_h5py
def test_classify_echo_fuzzy(fuzzy_data):
    dat, swp = fuzzy_data
    weights = {
        "zdr": 0.4,
        "rho": 0.4,
        "rho2": 0.4,
        "phi": 0.1,
        "dop": 0.1,
        "map": 0.5,
    }
    prob, mask = classify.classify_echo_fuzzy(dat, weights=weights)
    np.testing.assert_array_equal(
        prob[0, :4],
        np.array(
            [
                0.052631578947368425,
                0.1803048097462205,
                0.052631578947368425,
                0.052631578947368425,
            ]
        ),
    )

    moments = dict(rho="rho", phi="phi", dop="dop", zdr="zdr", map="map")
    probx, maskx = swp.wrl.classify.classify_echo_fuzzy(moments, weights=weights)

    np.testing.assert_array_almost_equal(probx.values, prob)
    np.testing.assert_array_equal(maskx.values, mask)


@pytest.fixture()
def cloudtype_data():
    # read the radar volume scan
    filename = "hdf5/20130429043000.rad.bewid.pvol.dbzh.scan1.hdf"
    filename = get_wradlib_data_file(filename)
    pvol = io.read_opera_hdf5(filename)
    nrays = int(pvol["dataset1/where"]["nrays"])
    nbins = int(pvol["dataset1/where"]["nbins"])
    val = pvol["dataset1/data1/data"]
    gain = float(pvol["dataset1/data1/what"]["gain"])
    offset = float(pvol["dataset1/data1/what"]["offset"])
    val = val * gain + offset
    rscale = int(pvol["dataset1/where"]["rscale"])
    elangle = pvol["dataset1/where"]["elangle"]
    coord = georef.sweep_centroids(nrays, rscale, nbins, elangle)
    site = (
        pvol["where"]["lon"],
        pvol["where"]["lat"],
        pvol["where"]["height"],
    )

    coord, proj_radar = georef.spherical_to_xyz(
        coord[..., 0],
        coord[..., 1],
        coord[..., 2],
        site,
        re=6370040.0,
        ke=4.0 / 3.0,
    )
    filename = "hdf5/SAFNWC_MSG3_CT___201304290415_BEL_________.h5"
    filename = get_wradlib_data_file(filename)
    sat_gdal = io.read_safnwc(filename)
    val_sat = georef.read_gdal_values(sat_gdal)
    coord_sat = georef.read_gdal_coordinates(sat_gdal)
    proj_sat = georef.read_gdal_projection(sat_gdal)
    coord_sat = georef.reproject(coord_sat, src_crs=proj_sat, trg_crs=proj_radar)
    coord_radar = coord
    interp = ipol.Nearest(
        coord_sat[..., 0:2].reshape(-1, 2), coord_radar[..., 0:2].reshape(-1, 2)
    )
    val_sat = interp(val_sat.ravel()).reshape(val.shape)
    timelag = 9 * 60
    wind = 10
    error = np.absolute(timelag) * wind
    dat = dict(val=val, val_sat=val_sat, rscale=rscale, error=error)
    yield dat


@requires_gdal
@requires_h5py
def test_filter_cloudtype(cloudtype_data):
    val = cloudtype_data["val"]
    val_sat = cloudtype_data["val_sat"]
    rscale = cloudtype_data["rscale"]
    error = cloudtype_data["error"]
    nonmet = classify.filter_cloudtype(val, val_sat, scale=rscale, smoothing=error)
    nclutter = np.sum(nonmet)
    assert nclutter == 8141
    nonmet = classify.filter_cloudtype(
        val, val_sat, scale=rscale, smoothing=error, low=True
    )
    nclutter = np.sum(nonmet)
    assert nclutter == 17856


@pytest.fixture
def class_data():
    @dataclass(init=False, repr=False, eq=False)
    class TestHydrometeorClassification:
        filename = get_wradlib_data_file("misc/msf_xband.gz")
        msf = io.get_membership_functions(filename)
        msf_idp = msf[0, 0, :, 0]
        msf_obs = msf[..., 1:]

        hmca = np.array(
            [
                [4.34960938, 15.68457031, 14.62988281],
                [7.78125, 5.49902344, 5.03808594],
                [0.49659729, 0.22286987, 0.86561584],
                [-9.11071777, -1.60217285, 11.15356445],
                [25.6, 25.6, 25.6],
            ]
        )

        msf_val = classify.msf_index_indep(msf_obs, msf_idp, hmca[0])
        fu = classify.fuzzyfi(msf_val, hmca)
        w = np.array([2.0, 1.0, 1.0, 1.0, 1.0])
        prob = classify.probability(fu, w)

    yield TestHydrometeorClassification


def test_msf_index_indep(class_data):
    tst = np.array([-20, 10, 110])
    res = np.array(
        [[[[0.0, 0.0, 0.0, 0.0], [5.0, 10.0, 35.0, 40.0], [0.0, 0.0, 0.0, 0.0]]]]
    )
    msf_val = classify.msf_index_indep(
        class_data.msf_obs[0:1, 0:1], class_data.msf_idp, tst
    )
    np.testing.assert_array_equal(msf_val, res)


def test_fuzzify(class_data):
    res = np.array(
        [
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )
    fu = classify.fuzzyfi(class_data.msf_val, class_data.hmca)
    np.testing.assert_array_equal(fu[0], res)


def test_probability(class_data):
    res = np.array(
        [
            [0.16666667, 0.5, 0.66666667],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.21230469, 0.33333333],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.33333333, 0.33333333],
            [0.0, 0.33333333, 0.47532552],
            [0.28997396, 0.5, 0.5],
            [0.28997396, 0.5, 0.33333333],
        ]
    )
    prob = classify.probability(class_data.fu, class_data.w)
    np.testing.assert_array_almost_equal(prob, res, decimal=8)


def test_classify(class_data):
    res_idx = np.array(
        [
            [1, 1, 1],
            [2, 2, 2],
            [3, 4, 4],
            [4, 5, 5],
            [5, 6, 6],
            [6, 11, 11],
            [7, 3, 3],
            [8, 7, 7],
            [11, 8, 10],
            [0, 0, 8],
            [9, 9, 9],
            [10, 10, 0],
        ]
    )
    res_vals = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.21230469, 0.33333333],
            [0.0, 0.33333333, 0.33333333],
            [0.0, 0.33333333, 0.33333333],
            [0.16666667, 0.5, 0.47532552],
            [0.28997396, 0.5, 0.5],
            [0.28997396, 0.5, 0.66666667],
        ]
    )

    hmc_idx, hmc_vals = classify.classify(class_data.prob, threshold=0.0)

    np.testing.assert_array_almost_equal(hmc_vals, res_vals)
    np.testing.assert_array_almost_equal(hmc_idx, res_idx)


@pytest.mark.parametrize("radar_type", ["df", "dp"])
def test_calculate_hmpr(radar_type):
    weights_file = get_wradlib_data_file("misc/hmcp_weights.nc")
    cent_file = get_wradlib_data_file(f"misc/hmcp_centroids_{radar_type}.nc")
    weights = xr.open_dataset(weights_file)
    cent = xr.open_dataset(cent_file)

    for htype in cent.hmc:
        cent_ave = cent.sel(hmc=htype).ave
        da = xr.DataArray([20], name="test", coords={"obs": ["TEMP"]})
        cent_ave = xr.concat([cent_ave, da], dim="obs").drop_vars("hmc")
        out = cent_ave.wrl.classify.calculate_hmpr(weights.weights, cent)
        np.testing.assert_allclose(out.sum("hmc").values, np.array(1.0))


def test_create_gpm_observations():
    input_file = get_wradlib_data_file(
        "gpm/2A-CS-VP-24.GPM.DPR.V9-20211125.20180625-S050710-E051028.024557.V07A.HDF5"
    )
    ds = io.open_gpm_dataset(input_file, group="FS").chunk(nray=1)
    ds = ds.set_coords(["Longitude", "Latitude"])
    ds = xr.decode_cf(ds)
    ds = ds.set_coords("height")
    ds = ds.assign_coords(nbin=ds.nbin.data, nscan=ds.nscan.data, nray=ds.nray.data)

    out = classify.create_gpm_observations(ds)

    assert out.sizes == {"obs": 4, "nscan": 284, "nray": 49, "nbin": 176}


@requires_netcdf
def test_create_gr_observations():
    input_file = get_wradlib_data_file("netcdf/KDDC_2018_0625_051138_min.cf")
    ds = xr.open_dataset(input_file, engine="cfradial1", group="sweep_2")
    mapping = {"ZH": "CZ", "ZDR": "DR", "KDP": "KD", "RHO": "RH"}

    out = classify.create_gr_observations(ds, mapping)

    assert out.sizes == {"obs": 4, "azimuth": 720, "range": 1832}


def _convective_steiner_sweep(values):
    """A (azimuth, range) sweep of reflectivity in dBZ."""
    naz, nrng, rscale = 360, 120, 500.0
    azimuth = np.linspace(0, 360, naz, endpoint=False)
    range_ = np.arange(nrng, dtype=float) * rscale + rscale / 2
    data = np.broadcast_to(np.asarray(values, dtype=float), (naz, nrng)).copy()
    return xr.DataArray(
        data,
        dims=("azimuth", "range"),
        coords={"azimuth": azimuth, "range": range_},
        name="DBZH",
    )


def _convective_steiner_field(background=20.0):
    """A sweep filled with a flat background, ready for a core to be planted."""
    return _convective_steiner_sweep(np.full((360, 120), background))


def test_convective_steiner_flat_below_intensity_threshold():
    assert not classify.convective_steiner(_convective_steiner_sweep(30.0)).values.any()


def test_convective_steiner_flat_above_intensity_threshold():
    """Echo above 40 dBZ is convective whatever it is embedded in."""
    assert classify.convective_steiner(_convective_steiner_sweep(45.0)).values.all()


def test_convective_steiner_isolated_core_expanded():
    """A 45 dBZ core in a 20 dBZ field expands by the 1 km convective radius."""
    dbzh = _convective_steiner_field(20.0)
    dbzh.values[59:62, 59:62] = 45.0
    result = classify.convective_steiner(dbzh)
    assert result.values[59:62, 59:62].all()
    assert result.values[60, 63]  # 2 gates beyond the core
    assert not result.values[60, 64]
    assert result.values[57, 60]  # 2 rays beyond the core
    assert not result.values[56, 60]
    assert not result.values[200, 100]  # the background stays stratiform


def test_convective_steiner_core_found_by_peakedness():
    """A weak but prominent core is caught by the peakedness criterion."""
    dbzh = _convective_steiner_field(30.0)
    dbzh.values[59:62, 59:62] = 38.0
    result = classify.convective_steiner(dbzh)
    assert result.values[59:62, 59:62].all()
    assert result.values[60, 67]  # 3 km expansion: 6 gates
    assert not result.values[60, 68]
    assert not result.values[200, 100]
    # without the peakedness criterion: nothing
    assert not classify.convective_steiner(dbzh, peakedness_min=39.0).values.any()


def test_convective_steiner_accessor():
    dbzh = _convective_steiner_field(45.0)
    result = dbzh.wrl.classify.convective_steiner()
    assert result.values.all()
    assert result.name == "convective"


def test_convective_steiner_unbound_method():
    """Calling the accessor method unbound dispatches on the passed object."""
    dbzh = _convective_steiner_field(45.0)
    result = classify.ClassifyMethods.convective_steiner(dbzh)
    assert result.values.all()
    assert result.name == "convective"
    np.testing.assert_array_equal(
        result.values, dbzh.wrl.classify.convective_steiner().values
    )
