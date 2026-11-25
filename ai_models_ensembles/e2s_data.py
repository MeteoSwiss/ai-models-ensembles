"""earth2studio DataSource adapters.

Two complementary helpers:

* `XarrayDataSource` - implements the e2s `DataSource` protocol over an
  in-memory `xr.Dataset`. Used to feed perturbed initial conditions back into
  a model rollout without round-tripping through disk.

* `build_data_source` - factory mapping a string spec ("arco", "cds", "gfs",
  "ifs", "file:/path/to.zarr") to the appropriate e2s data source.

The e2s `DataSource` protocol is duck-typed: any callable with signature
`(time: datetime | array, variable: str | list[str]) -> xr.DataArray` works.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from .swissclim_format import _e2s_var_to_long


class XarrayDataSource:
    """In-memory `xr.Dataset` exposed as an earth2studio `DataSource`.

    The wrapped dataset must already use earth2studio's variable lexicon
    (lowercase tokens like "u10m", "t2m", "u500"). Use `from_swissclim` to
    build one from a SwissClim-format dataset (long ECMWF names + 'level' dim).
    """

    def __init__(self, ds: xr.Dataset) -> None:
        self.ds = ds

    @classmethod
    def from_swissclim(cls, ds: xr.Dataset) -> "XarrayDataSource":
        """Build an XarrayDataSource from a SwissClim-format dataset.

        Inverts `e2s_to_swissclim`: stack `level` into per-channel variables
        like 'u500', 't850' and rename 'latitude'/'longitude' to 'lat'/'lon'.
        """
        from .swissclim_format import E2S_TO_SWISSCLIM

        long_to_e2s_head = {v: k for k, v in E2S_TO_SWISSCLIM.items()}
        flat: dict[str, xr.DataArray] = {}
        for name, da in ds.data_vars.items():
            head = long_to_e2s_head.get(name, name)
            if "level" in da.dims:
                for lvl in da["level"].values:
                    token = f"{head}{int(lvl)}"
                    flat[token] = da.sel(level=int(lvl)).drop_vars("level")
            else:
                flat[head] = da
        out = xr.Dataset(flat)
        if "latitude" in out.dims:
            out = out.rename({"latitude": "lat"})
        if "longitude" in out.dims:
            out = out.rename({"longitude": "lon"})
        if "init_time" in out.dims:
            out = out.rename({"init_time": "time"})
        return cls(out)

    def __call__(
        self,
        time: datetime | np.datetime64 | np.ndarray,
        variable: str | list[str],
    ) -> xr.DataArray:
        times = np.atleast_1d(np.array(time, dtype="datetime64[ns]"))
        var_list = [variable] if isinstance(variable, str) else list(variable)

        chans = []
        for v in var_list:
            if v in self.ds.data_vars:
                chans.append(self.ds[v].sel(time=times))
            else:
                head, level = _e2s_var_to_long(v)
                if head in self.ds.data_vars and "level" in self.ds[head].dims:
                    chans.append(self.ds[head].sel(time=times, level=level))
                else:
                    raise KeyError(f"Variable '{v}' not present in XarrayDataSource")

        stacked = xr.concat(chans, dim="variable")
        stacked = stacked.assign_coords(variable=("variable", var_list))
        # earth2studio sources return (time, variable, lat, lon); the concat puts
        # 'variable' first, which breaks the IO write of the initial state.
        canonical = [d for d in ("time", "variable", "lat", "lon") if d in stacked.dims]
        extras = [d for d in stacked.dims if d not in canonical]
        return stacked.transpose(*canonical, *extras)


def fetch_initial_conditions(
    source: str,
    init_time: datetime,
    variables: list[str] | None = None,
) -> xr.Dataset:
    """Materialise the initial-condition fields needed at `init_time` into memory.

    Returned dataset uses earth2studio variable tokens (e.g. 'u10m', 't500')
    and has a 'time' dim of length 1.
    """
    ds_handle = build_data_source(source, materialise=False)
    if variables is None:
        # Best-effort: pull a small default surface set; callers should pass
        # the model's input variables explicitly when they know them.
        variables = ["u10m", "v10m", "t2m", "msl"]
    arr = ds_handle(np.datetime64(init_time, "ns"), variables)
    return arr.to_dataset("variable") if "variable" in arr.dims else arr.to_dataset()


def _ifs_analysis_source(zarr_path: str) -> XarrayDataSource:
    """Build an XarrayDataSource serving the lead_time=0 slice of an IFS zarr.

    The lead_time=0 step of an IFS forecast is the IFS analysis at that
    init_time. If the zarr has an `ensemble` dim (IFS ENS), we keep only
    member 0 (the control's analysis is identical to ensemble member 0's at
    t=0; with IFS ENS members 1..50 also share the analysis at t=0).

    Expects a SwissClim-format zarr (init_time, lead_time, ensemble?,
    latitude, longitude, level?, ECMWF long names). Variable names are
    converted to the earth2studio lexicon by `XarrayDataSource.from_swissclim`.
    """
    ds = xr.open_zarr(zarr_path, consolidated=True)
    if "lead_time" in ds.dims:
        ds = ds.isel(lead_time=0).drop_vars("lead_time", errors="ignore")
    if "ensemble" in ds.dims:
        ds = ds.isel(ensemble=0).drop_vars("ensemble", errors="ignore")
    return XarrayDataSource.from_swissclim(ds)


class MergedDataSource:
    """Wraps two data sources. For each requested variable, tries the primary;
    on KeyError falls back to the secondary.

    Phase 5: the IC zarr only carries the perturbed atmospheric variables
    (z/t/u/v/q/w on PLs + msl/2t/10u/10v/100u/100v/sp/tcwv on the surface)
    that ECMWF's EDA actually perturbs per member. Surface/boundary fields
    that the AI model also needs (d2m, soil temperature/moisture, snow,
    sea-ice, SST, land-sea mask) are not member-stratified in MARS
    type=pf step=0 anyway -- they come from the deterministic background
    and are shared across all members. So we serve those from the base
    CDS analysis (already cached at /iopsstor/.../e2s_cache/cds/ from
    the production aifs_perturbed runs, so no new CDS calls).
    """

    def __init__(self, primary: Any, fallback: Any) -> None:
        self.primary = primary
        self.fallback = fallback

    def __call__(
        self,
        time: datetime | np.datetime64 | np.ndarray,
        variable: str | list[str],
    ) -> xr.DataArray:
        var_list = [variable] if isinstance(variable, str) else list(variable)
        chans = []
        for v in var_list:
            try:
                chans.append(self.primary(time, v))
            except KeyError:
                chans.append(self.fallback(time, v))
        stacked = xr.concat(chans, dim="variable")
        stacked = stacked.assign_coords(variable=("variable", var_list))
        # Match earth2studio CDS dim order: (time, variable, lat, lon).
        # XarrayDataSource concats put 'variable' first; AIFS's handshake
        # requires it AFTER 'time' (see aifs.output_coords).
        canonical = [d for d in ("time", "variable", "lat", "lon") if d in stacked.dims]
        extras = [d for d in stacked.dims if d not in canonical]
        return stacked.transpose(*canonical, *extras)


def ifs_ens_member_ic_source(
    zarr_path: str,
    member_id: int,
    cached_ds: xr.Dataset | None = None,
    fallback_source: Any | None = None,
) -> tuple[Any, xr.Dataset]:
    """Serve IFS-ENS perturbed-analysis member `member_id` as a per-member IC.

    Phase 5: instead of every ensemble member starting from one shared ERA5
    analysis, member k is initialised from a stratified IFS-ENS perturbed-
    analysis member, combining real EDA-derived IC spread with the weight
    perturbation applied elsewhere. `cached_ds` lets the caller open the
    (lazy) store once and reuse it across members. The store is SwissClim-
    format with an `ensemble` dim and either a pure-analysis layout (no
    `lead_time`) or a forecast layout whose `lead_time=0` slice is the
    analysis. Variable-name -> earth2studio lexicon conversion and the
    init_time -> time rename happen in `from_swissclim`, so the model can
    request both T and T-6h as long as the store carries those init_times.

    Per-paper stratification: the IFS-ENS 50-member ensemble has adjacent
    members that can share EDA centroids, so a stride-5 stratified subset
    `[0, 5, 10, ..., 45]` is the standard 10-of-50 mapping the paper uses
    elsewhere (headline IFS-ENS + Milton); we apply the same here.
    `member_id = 0..9` -> IFS-ENS member `0, 5, 10, ..., 45`. Stride is
    computed dynamically so callers can ask for any small N out of the
    available ensemble dim and still get an evenly-spaced subset.

    When `fallback_source` is provided, return a `MergedDataSource` that
    falls back for surface/boundary fields the IC zarr does not carry
    (e.g. d2m, soil temperature/moisture, snow depth, land-sea mask).
    Those fields are shared across all members anyway in ECMWF's EDA.
    """
    if cached_ds is None:
        cached_ds = xr.open_zarr(zarr_path)
        if "lead_time" in cached_ds.dims:
            cached_ds = cached_ds.isel(lead_time=0).drop_vars("lead_time", errors="ignore")
    # Stride-5 stratified mapping for the 50-member IFS-ENS; matches the
    # rest of the paper's IFS-ENS 10-of-50 selection. Note this is not
    # gated on n_ens == 50 because the stride is derived from the store.
    n_ens = int(cached_ds.sizes.get("ensemble", 1))
    stride = max(1, n_ens // 10)
    actual_ensemble = (member_id * stride) % n_ens
    member = cached_ds.isel(ensemble=actual_ensemble).drop_vars("ensemble", errors="ignore")
    primary = XarrayDataSource.from_swissclim(member)
    if fallback_source is None:
        return primary, cached_ds
    return MergedDataSource(primary, fallback_source), cached_ds


def build_data_source(spec: str, materialise: bool = False) -> Any:
    """Factory for earth2studio DataSource objects.

    Accepted specs:
      * "arco"               - Google's ARCO ERA5
      * "cds"                - Copernicus CDS (requires ~/.cdsapirc)
      * "gfs"                - NOAA GFS analysis
      * "ifs"                - ECMWF IFS open data
      * "ifs_ens"            - ECMWF IFS ensemble open data
      * "wb2"                - WeatherBench2 ERA5 zarr
      * "file:PATH"          - local zarr/netCDF (raw xr.open_dataset/open_zarr)
      * "swissclim:PATH"     - local SwissClim/WB2-format zarr with a 'time' dim
                               (ECMWF long names, 'level' dim), e.g. the ERA5
                               truth zarrs on Clariden
      * "ifs_analysis:PATH"  - SwissClim-format IFS zarr; serves lead_time=0
                               slice as the analysis IC (recommended for fair
                               cross-model comparison).
    """
    if spec.startswith("ifs_analysis:"):
        return _ifs_analysis_source(spec[len("ifs_analysis:") :])
    if spec.startswith("swissclim:"):
        return XarrayDataSource.from_swissclim(xr.open_zarr(spec[len("swissclim:") :]))
    if spec.startswith("file:"):
        path = spec[len("file:") :]
        return XarrayDataSource(
            xr.open_dataset(path) if Path(path).is_file() else xr.open_zarr(path)
        )

    from earth2studio import data as e2s_data  # type: ignore

    table = {
        "arco": "ARCO",
        "cds": "CDS",
        "gfs": "GFS",
        "ifs": "IFS",
        "ifs_ens": "IFS_ENS",
        "wb2": "WB2ERA5",
    }
    cls_name = table.get(spec.lower())
    if cls_name is None:
        raise ValueError(f"Unknown data source '{spec}'. Known: {sorted(table)} or 'file:PATH'.")
    cls = getattr(e2s_data, cls_name)
    return cls()


# -- Additive initial-condition perturbations around the ERA5 analysis ---------
#
# Two IC arms that keep the base analysis (ERA5 from ARCO or CDS, exactly as in
# the weight-only runs) and add a per-member perturbation field, scaled by an
# inference-time amplitude:
#
#   eda_recentred : IFS-ENS perturbed analysis minus the 50-member mean at the
#                   same time, i.e. the EDA/SV perturbation re-centred on ERA5.
#                   Unlike `ifs_ens_member_ic_source`, the unperturbed state is
#                   ERA5, so no IFS-minus-ERA5 analysis offset enters the IC.
#   rfp           : random-field perturbation (Magnusson et al. 2009): the
#                   difference of two ERA5 states drawn at random from other
#                   years within +-30 days of the init's calendar date. Needs
#                   no ensemble data assimilation.
#
# Only the atmospheric fields an EDA perturbs are touched; static, land-surface
# and forcing fields stay at the base analysis.

PERTURBED_IC_VARS: frozenset[str] = frozenset(
    {
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "100m_u_component_of_wind",
        "100m_v_component_of_wind",
        "2m_temperature",
        "mean_sea_level_pressure",
        "surface_pressure",
        "total_column_water_vapour",
        "geopotential",
        "temperature",
        "u_component_of_wind",
        "v_component_of_wind",
        "specific_humidity",
        "vertical_velocity",
    }
)

RFP_WINDOW_DAYS = 30
RFP_HOURS = (0, 6, 12, 18)
# Random states come from the 1990-2019 ERA5 climatology (the CRPSS reference
# period), read from the local hourly 0.25 deg WeatherBench-2 archive
# (1959-2021, 37 levels; same env override as tools/_env.py).
RFP_POOL = os.environ.get(
    "AIENS_WB2_ORIGINAL", "/capstor/store/cscs/swissai/weatherbench/weatherbench2_original"
)
RFP_YEARS = tuple(range(1990, 2020))


def _mix64(*parts: int) -> int:
    """splitmix64-style avalanche of several integers into one 63-bit seed."""
    mults = (0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 0xF1357AEA2E62A9C5, 0xA24BAED4963EE407)
    z = 0
    for i, p in enumerate(parts):
        z = (z + int(p) * mults[i % len(mults)]) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF


def _select_field(da: xr.DataArray, level: int | None) -> xr.DataArray | None:
    """Select one (variable, level) channel; None if the level does not match."""
    if "level" in da.dims:
        if level is None or level not in set(int(x) for x in da["level"].values):
            return None
        return da.sel(level=level)
    return None if level is not None else da


class AdditivePerturbedSource:
    """Base data source plus an additive per-channel perturbation.

    `pert_fn(time, long_name, level)` returns the perturbation on the base grid
    (latitude 90..-90, longitude 0..359.75 at 0.25 deg) or None to leave that
    channel unperturbed. Every requested time (e.g. T-6h and T for two-step
    models) is perturbed by the same callable.
    """

    def __init__(self, base: Any, pert_fn: Any, grid: tuple[np.ndarray, np.ndarray]) -> None:
        self.base = base
        self.pert_fn = pert_fn
        self.grid_lat, self.grid_lon = grid

    def __call__(
        self,
        time: datetime | np.datetime64 | np.ndarray,
        variable: str | list[str],
    ) -> xr.DataArray:
        da = self.base(time, variable)
        lat_name = "lat" if "lat" in da.dims else "latitude"
        lon_name = "lon" if "lon" in da.dims else "longitude"
        if not (
            np.allclose(da[lat_name].values, self.grid_lat)
            and np.allclose(da[lon_name].values, self.grid_lon)
        ):
            raise ValueError("base source grid does not match the perturbation grid")
        arr = np.array(da.values, copy=True)
        tdim = da.dims.index("time")
        vdim = da.dims.index("variable")
        n_pert = 0
        for ti, t in enumerate(da["time"].values):
            for vi, v in enumerate(da["variable"].values):
                long_name, level = _e2s_var_to_long(str(v))
                if long_name not in PERTURBED_IC_VARS:
                    continue
                p = self.pert_fn(np.datetime64(t, "ns"), long_name, level)
                if p is None:
                    continue
                idx = [slice(None)] * arr.ndim
                idx[tdim] = ti
                idx[vdim] = vi
                arr[tuple(idx)] += p.astype(arr.dtype)
                n_pert += 1
        print(f"[IC] perturbed {n_pert} (time, channel) slices of {arr.shape}", flush=True)
        return da.copy(data=arr)


def eda_recentred_pert(ic_ds: xr.Dataset, ens_index: int, amplitude: float) -> Any:
    """IFS-ENS perturbation of member `ens_index`, re-centred on the ensemble mean.

    `ic_ds` is the SwissClim-format perturbed-analysis store (ensemble,
    init_time, [level,] latitude, longitude). The store keeps all 50 members in
    one chunk per (time, level), so the mean costs no extra read.
    """

    def fn(t: np.datetime64, long_name: str, level: int | None) -> np.ndarray | None:
        if long_name not in PERTURBED_IC_VARS or long_name not in ic_ds.data_vars:
            return None
        da = _select_field(ic_ds[long_name], level)
        if da is None or "init_time" not in da.dims:
            return None
        ens = da.sel(init_time=t).values.astype(np.float64)
        return amplitude * (ens[ens_index] - ens.mean(axis=0))

    return fn


def rfp_pert(
    init_time: datetime,
    member_id: int,
    seed: int,
    amplitude: float,
    beta: float,
    pool: str = RFP_POOL,
) -> tuple[Any, tuple[datetime, datetime]]:
    """Random-field perturbation: amplitude * beta * (X(t_a) - X(t_b)).

    t_a and t_b are drawn per (init, member) from the 00/06/12/18 UTC ERA5
    states of two different years in RFP_YEARS (1990-2019), within
    +-RFP_WINDOW_DAYS of the init's calendar date. For the earlier input time of
    a two-step model the pair is shifted by the same offset, so the
    perturbation tendency is itself a difference of ERA5 tendencies. `beta`
    scales the raw difference to the IFS-EDA perturbation amplitude. Fields are
    cached per (variable, time): the archive stores all levels of a 3D variable
    in one chunk, so each chunk is read once per member.
    """
    from datetime import timedelta

    store = xr.open_zarr(pool, consolidated=True)
    init_hours = int((init_time - datetime(1970, 1, 1)).total_seconds()) // 3600
    rng = np.random.default_rng(_mix64(seed + member_id, init_hours, 10_000))
    ya, yb = (int(y) for y in rng.choice(RFP_YEARS, size=2, replace=False))
    offsets = [
        timedelta(days=k, hours=h)
        for k in range(-RFP_WINDOW_DAYS, RFP_WINDOW_DAYS + 1)
        for h in RFP_HOURS
    ]
    anchor = init_time.replace(hour=0, minute=0)
    t_a = anchor.replace(year=ya) + offsets[rng.integers(len(offsets))]
    t_b = anchor.replace(year=yb) + offsets[rng.integers(len(offsets))]
    init64 = np.datetime64(init_time, "ns")
    cache: dict[tuple[str, np.datetime64], xr.DataArray] = {}

    def field(long_name: str, tt: np.datetime64, level: int | None) -> np.ndarray | None:
        key = (long_name, tt)
        if key not in cache:
            da = store[long_name]
            if "time" not in da.dims:
                return None
            cache[key] = da.sel(time=tt).load()
        da = _select_field(cache[key], level)
        return None if da is None else da.values.astype(np.float64)

    def fn(t: np.datetime64, long_name: str, level: int | None) -> np.ndarray | None:
        if long_name not in PERTURBED_IC_VARS or long_name not in store.data_vars:
            return None
        offset = int((t - init64).astype("timedelta64[s]").astype(int))
        xa = field(long_name, np.datetime64(t_a + timedelta(seconds=offset), "ns"), level)
        xb = field(long_name, np.datetime64(t_b + timedelta(seconds=offset), "ns"), level)
        if xa is None or xb is None:
            return None
        return amplitude * beta * (xa - xb)

    return fn, (t_a, t_b)


__all__ = [
    "RFP_POOL",
    "AdditivePerturbedSource",
    "XarrayDataSource",
    "build_data_source",
    "eda_recentred_pert",
    "fetch_initial_conditions",
    "ifs_ens_member_ic_source",
    "rfp_pert",
]
