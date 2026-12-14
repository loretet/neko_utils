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
