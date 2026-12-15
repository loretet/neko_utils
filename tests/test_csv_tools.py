"""Sanity checks for the SGS statistics reader. Run with: pytest tests"""
import numpy as np
import pytest

from neko_utils import csv_to_xr


def write_csv(path, n_stats):
    """Two times, two heights. Statistic number i has the value i + time."""
    rows = [[t, z] + [i + t for i in range(1, n_stats + 1)]
            for t in (10.0, 20.0) for z in (0.0, 5.0)]
    np.savetxt(path, rows, delimiter=",")
    return str(path)


@pytest.mark.parametrize("type, names", [
    ("fluid_sgs", ["nut", "uu_sgs", "vv_sgs", "ww_sgs", "uv_sgs", "uw_sgs", "vw_sgs"]),
    ("scalar_sgs", ["alphat", "alphatdsdx", "alphatdsdy", "alphatdsdz"]),
])
def test_sgs_columns_are_read_in_order_and_unchanged(tmp_path, type, names):
    ds = csv_to_xr(write_csv(tmp_path / "a.csv", len(names)), type=type)
    assert list(ds.data_vars) == names
    assert dict(ds.sizes) == {"time": 2, "z": 2}
    for i, name in enumerate(names, start=1):
        np.testing.assert_allclose(ds[name].sel(time=20.0), i + 20.0)


def test_wrong_number_of_columns_raises(tmp_path):
    with pytest.raises(ValueError, match="columns"):
        csv_to_xr(write_csv(tmp_path / "a.csv", 7), type="scalar_sgs")


# Column order of the full ("basic=False") files, without time and height
FLUID_NAMES = """p u v w pp uu vv ww uv uw vw uuu vvv www uuv uuw uvv uvw vvw uww vww
    uuuu vvvv wwww ppp pppp pu pv pw pdudx pdudy pdudz pdvdx pdvdy pdvdz
    pdwdx pdwdy pdwdz e11 e22 e33 e12 e13 e23""".split()
SCALAR_NAMES = """s us vs ws ss sss ssss uss vss wss uus vvs wws uvs uws vws ps
    pdsdx pdsdy pdsdz udsdx udsdy udsdz vdsdx vdsdy vdsdz wdsdx wdsdy wdsdz
    sdudx sdudy sdudz sdvdx sdvdy sdvdz sdwdx sdwdy sdwdz ess eus evs ews""".split()


def write_raw_moments(path, names, samples):
    """One time, one height. Gradient and dissipation columns are set to zero."""
    values = [0.0 if ("d" in n or "e" in n)
              else np.mean(np.prod([samples[x] for x in n], axis=0))
              for n in names]
    np.savetxt(path, [[1.0, 0.0] + values], delimiter=",")
    return str(path)


def test_second_and_third_order_are_central_moments(tmp_path):
    rng = np.random.default_rng(seed=1)
    base = rng.gamma(2.0, size=1000)  # skewed, shared so variables correlate
    samples = {x: mean + base * weight + rng.gamma(2.0, size=base.size)
               for x, mean, weight in [("p", 1.0, 0.3), ("u", 8.0, 0.5),
                                       ("v", -2.0, -0.7), ("w", 0.5, 1.1),
                                       ("s", 3.0, -0.4)]}

    fluid = write_raw_moments(tmp_path / "f.csv", FLUID_NAMES, samples)
    scalar = write_raw_moments(tmp_path / "s.csv", SCALAR_NAMES, samples)
    datasets = [
        (csv_to_xr(fluid, type="fluid", basic=False), FLUID_NAMES),
        (csv_to_xr(scalar, type="scalar", basic=False, fluid_csv=fluid), SCALAR_NAMES),
    ]

    for ds, names in datasets:
        for name in names:
            if len(name) in (2, 3) and "d" not in name and "e" not in name:
                expected = np.mean(np.prod(
                    [samples[x] - samples[x].mean() for x in name], axis=0))
                np.testing.assert_allclose(ds[name], expected, rtol=1e-8,
                                           err_msg=name)


def test_scalar_full_with_fluid_basic_matches_fluid_full(tmp_path):
    rng = np.random.default_rng(seed=2)
    samples = {x: m + rng.gamma(2.0, size=500) for x, m in
               [("p", 1.0), ("u", 8.0), ("v", -2.0), ("w", 0.5), ("s", 3.0)]}
    fluid_full = write_raw_moments(tmp_path / "ff.csv", FLUID_NAMES, samples)
    fluid_basic = write_raw_moments(tmp_path / "fb.csv", FLUID_NAMES[:11], samples)
    scalar = write_raw_moments(tmp_path / "s.csv", SCALAR_NAMES, samples)
    a = csv_to_xr(scalar, type="scalar", basic=False, fluid_csv=fluid_full)
    b = csv_to_xr(scalar, type="scalar", basic=False, fluid_csv=fluid_basic)
    for name in a.data_vars:
        np.testing.assert_allclose(b[name], a[name], err_msg=name)
