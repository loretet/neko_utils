# neko_utils/csv_tools.py

import pandas as pd
import xarray as xr
import neko_utils as nk

def _second_moment(a, b, ds, fluid_stat):
    """Returns <a'b'>, looked up as "ab" or "ba" in ds first, then in fluid_stat."""
    for data in (ds, fluid_stat):
        for name in (a + b, b + a):
            if name in data:
                return data[name]
    raise KeyError(f"Second-order moment of {a} and {b} not found.")

def csv_to_xr(path, type="fluid", basic=True, height="z",fluid_csv=None, save=False):
    """
    Converts csv Neko file into xarray DataSet.

    Input: 
        path (str) = path to CSV file with Neko data
        basic (bool) = if True, the function assumes the csv file has the "basic"
                       variables from Neko documentation
        height (str) = name of the vertical coordinate in the xarray DataSet to create
        type (str) = "fluid", "scalar", "fluid_sgs" or "scalar_sgs" depending on
                     the type of csv file. "basic" is ignored for the SGS types
        fluid_csv (str) = path to the corresponding fluid csv file when type="scalar" to import velocity/pressure
                          (its "basic" setting is detected automatically and can differ from the scalar file)
        save (bool) = if True, saves the xarray DataSet to a netCDF file
         
    Output: xarray DataSet with the time (time) and height (z) as coordinates.
            Higher order statistics have the mean component removed.
            All variables have shape (time, height).

    SGS variables are returned as written by Neko (SI units, K for temperature):
        fluid_sgs:  nut [m2/s], uu_sgs ... vw_sgs = <2 nut S_ij> [m2/s2]
        scalar_sgs: alphat [m2/s], alphatdsdx/y/z = <alphat ds/dx_i> [K m/s]
    Note the sign: the SGS stress and SGS scalar flux are MINUS these values,
    e.g. total uw = ds.uw - sgs.uw_sgs and total ws = ds.ws - sgs.alphatdsdz

    Usage: ds = csv_to_xr(/path/to/csv, basic=True, height="z")
    """

    if type=="fluid":
        if basic:
            vars = [
                "p", "u", "v", "w", "pp", "uu", "vv", "ww", "uv", "uw", "vw"
            ] 
        else:
            vars = [
                "p", "u", "v", "w", "pp", "uu", "vv", "ww", "uv", "uw", "vw", "uuu", "vvv", "www", 
                "uuv", "uuw", "uvv", "uvw", "vvw", "uww", "vww", "uuuu", "vvvv", "wwww", "ppp", 
                "pppp", "pu", "pv", "pw", "pdudx", "pdudy", "pdudz", "pdvdx", "pdvdy", "pdvdz", 
                "pdwdx", "pdwdy", "pdwdz", "e11", "e22", "e33", "e12", "e13", "e23"
            ]
    elif type=="scalar":
        if basic:
            vars = [
                "s", "us", "vs", "ws", "ss"
            ]
        else:
            vars = [
                "s", "us", "vs", "ws", "ss", "sss", "ssss",
                "uss", "vss", "wss", "uus", "vvs", "wws","uvs", "uws", "vws", "ps",
                "pdsdx", "pdsdy", "pdsdz",
                "udsdx", "udsdy", "udsdz",
                "vdsdx", "vdsdy", "vdsdz",
                "wdsdx", "wdsdy", "wdsdz",
                "sdudx", "sdudy", "sdudz",
                "sdvdx", "sdvdy", "sdvdz",
                "sdwdx", "sdwdy", "sdwdz",
                "ess", "eus", "evs", "ews"
            ]
    elif type=="fluid_sgs":
        vars = ["nut", "uu_sgs", "vv_sgs", "ww_sgs", "uv_sgs", "uw_sgs", "vw_sgs"]
    elif type=="scalar_sgs":
        vars = ["alphat", "alphatdsdx", "alphatdsdy", "alphatdsdz"]
    else:
        raise ValueError(f"Unknown type '{type}'.")


    col_names = ['time', height] + [var for var in vars]
    
    # pandas silently shifts the columns if the number of names does not match
    n_columns = pd.read_csv(path, header=None, nrows=1).shape[1]
    if n_columns != len(col_names):
        raise ValueError(f"{path} has {n_columns} columns, but type='{type}', "
                         f"basic={basic} expects {len(col_names)}.")

    # Explicitly define header behavior to prevent data loss
    df = pd.read_csv(path, header=None, names=col_names) 

    # Round the GLL coordinates to eliminate floating-point sparsity
    df[height] = df[height].round(6)

    # "Pivot"
    ds = df.groupby(['time', height]).mean().to_xarray()

    # SGS statistics are used as they are: there is no mean to remove
    if type in ("fluid_sgs", "scalar_sgs"):
        if save:
            ds.to_netcdf(path.replace('.csv', '.nc'))
        return ds

    if type == "fluid":
        fluid_stat = ds
    elif type == "scalar":
        if fluid_csv is None:
            raise TypeError("For scalar csv files, please provide the corresponding fluid csv file path.")
        # The fluid file may have a different set of stats than the scalar one,
        # so its "basic" is inferred from the number of columns (13 or 46)
        fluid_is_basic = pd.read_csv(fluid_csv, header=None, nrows=1).shape[1] <= 13
        fluid_stat = nk.csv_to_xr(fluid_csv, type="fluid", basic=fluid_is_basic, height=height)

    for var in vars:  # vars with gradients and e_ij are not treated
        if len(var) > 1 and "d" not in var and "e" not in var:
            if len(var) == 2:
                if var[0] != "s":
                    ds[var] -= fluid_stat[var[0]] * ds[var[1]]
                else:
                    ds[var] -= ds[var[0]] * ds[var[1]]
            elif len(var) == 3:
                # <a'b'c'> = <abc> - A<b'c'> - B<a'c'> - C<a'b'> - ABC
                # (capitals are means; second order is already central here)
                a, b, c = var
                A, B, C = [ds["s"] if x == "s" else fluid_stat[x] for x in var]
                ab = _second_moment(a, b, ds, fluid_stat)
                ac = _second_moment(a, c, ds, fluid_stat)
                bc = _second_moment(b, c, ds, fluid_stat)
                ds[var] -= A * bc + B * ac + C * ab + A * B * C
            elif len(var) == 4:
                ds[var] -= ds[var[0]] ** 4

    if save:
        ds.to_netcdf(path.replace('.csv', '.nc'))
    return ds
