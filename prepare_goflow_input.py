#!/usr/bin/env python3
"""Build a GOFLOW satellite-input NetCDF from GOES frames and V6 masks.

The downloader writes one ``goes18_YYYYMMDD_HHMM.nc`` file per scan, with
Band 14 brightness temperature in ``2km/C14``.  ``run_mask.py`` writes the
matching ``cloudmask_YYYYMMDD_HHMM.nc`` file.  This program pairs those files,
computes log10(|grad C14|) in K/m on the curvilinear GOES grid, and writes the
time-series variables expected by GOFLOW: ``BT``, ``log_gradT``, and ``mask``.

Example
-------
python3 prepare_goflow_input.py \
  --indir /project/pi_nicholas_pizzo_uri_edu/colton_goflow/goes \
  --mask-dir /project/pi_nicholas_pizzo_uri_edu/colton_goflow/goes/cloudmask \
  --output /project/pi_nicholas_pizzo_uri_edu/colton_goflow/goes/goflow_input_20241003_20241012.nc \
  --start 20241003_0000 --end 20241012_2350

No cloud-mask thresholds are changed.  The V6 CLEAR class is translated to 1
and every other existing class to 0 because that is the binary convention used
by ``inf_llc_stage1.py`` when it gates GOFLOW's output.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from netCDF4 import Dataset, date2num


STAMP_RE = re.compile(r"(\d{8}_\d{4})")
SOURCE_RE = re.compile(r"^goes18_(\d{8}_\d{4})\.nc$")
TIME_UNITS = "seconds since 1970-01-01 00:00:00 UTC"
EARTH_RADIUS_M = 6_371_000.0
LOG_GRAD_MIN = -19.0
LOG_GRAD_MAX = 0.0
MASK_NAMES = (
    "CLOUD_CLASS_COMBINED_V6",
    "cloud_class_combined_v6",
    "cloud_class_combined",
    "combined_class",
    "combined",
    "class",
    "mask",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--indir", type=Path, required=True, help="directory containing goes18_*.nc and grids/")
    p.add_argument("--mask-dir", type=Path, required=True, help="directory containing cloudmask_*.nc")
    p.add_argument("--output", type=Path, required=True, help="GOFLOW-ready NetCDF to create")
    p.add_argument("--start", help="first timestamp, YYYYMMDD_HHMM (inclusive)")
    p.add_argument("--end", help="last timestamp, YYYYMMDD_HHMM (inclusive)")
    p.add_argument("--clear-value", type=int, default=None,
                   help="CLEAR class value; normally detected from flag metadata (fallback: 0)")
    p.add_argument("--compression", type=int, default=2, choices=range(0, 10))
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def stamp_from_path(path: Path) -> str | None:
    match = STAMP_RE.search(path.name)
    return match.group(1) if match else None


def discover_sources(indir: Path, start: str | None, end: str | None) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(indir.glob("goes18_*.nc")):
        match = SOURCE_RE.match(path.name)
        if not match:
            continue
        stamp = match.group(1)
        if start and stamp < start:
            continue
        if end and stamp > end:
            continue
        result[stamp] = path
    return result


def discover_masks(mask_dir: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(mask_dir.glob("*.nc")):
        stamp = stamp_from_path(path)
        if stamp:
            result[stamp] = path
    return result


def all_variables(group):
    for variable in group.variables.values():
        yield variable
    for subgroup in group.groups.values():
        yield from all_variables(subgroup)


def find_mask_variable(root: Dataset):
    variables = list(all_variables(root))
    by_lower_name = {variable.name.lower(): variable for variable in variables}
    for name in MASK_NAMES:
        variable = by_lower_name.get(name.lower())
        if variable is not None:
            return variable
    for variable in variables:
        lower = variable.name.lower()
        if "class" in lower and "cloud" in lower:
            return variable
    available = ", ".join(sorted(variable.name for variable in variables))
    raise KeyError(f"no V6 combined cloud-class variable found; available variables: {available}")


def clear_value_from_metadata(variable, requested: int | None) -> int:
    if requested is not None:
        return requested
    meanings = str(getattr(variable, "flag_meanings", "")).replace(",", " ").split()
    values = getattr(variable, "flag_values", None)
    if values is not None and meanings:
        values = np.asarray(values).ravel()
        for index, meaning in enumerate(meanings):
            if meaning.lower() == "clear" and index < len(values):
                return int(values[index])
    return 0


def read_2d(variable) -> np.ndarray:
    values = np.ma.filled(variable[:], np.nan)
    values = np.asarray(values)
    while values.ndim > 2 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 2:
        raise ValueError(f"{variable.name} must reduce to 2-D; found shape {values.shape}")
    return values


def orient(values: np.ndarray, shape: tuple[int, int], label: str) -> np.ndarray:
    if values.shape == shape:
        return values
    if values.T.shape == shape:
        return values.T
    raise ValueError(f"{label} shape {values.shape} does not match grid shape {shape}")


def read_c14(path: Path, shape: tuple[int, int]) -> tuple[np.ndarray, float]:
    with Dataset(path, "r") as root:
        if "2km" not in root.groups or "C14" not in root.groups["2km"].variables:
            raise KeyError(f"{path}: missing 2km/C14")
        group = root.groups["2km"]
        bt = orient(read_2d(group.variables["C14"]), shape, f"{path}: 2km/C14").astype(np.float32)
        time_var = group.variables.get("time")
        if time_var is not None:
            from netCDF4 import num2date
            value = float(np.asarray(time_var[:]).ravel()[0])
            when = num2date(value, time_var.units, getattr(time_var, "calendar", "standard"),
                            only_use_cftime_datetimes=False)
            timestamp = float(date2num(when, TIME_UNITS, calendar="standard"))
        else:
            stamp = stamp_from_path(path)
            when = datetime.strptime(stamp, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            timestamp = when.timestamp()
    return bt, timestamp


def read_binary_mask(path: Path, shape: tuple[int, int], requested_clear: int | None) -> tuple[np.ndarray, int, str]:
    with Dataset(path, "r") as root:
        variable = find_mask_variable(root)
        classes = orient(read_2d(variable), shape, f"{path}: {variable.name}")
        clear_value = clear_value_from_metadata(variable, requested_clear)
        valid = np.isfinite(classes)
        binary = (valid & (classes == clear_value)).astype(np.uint8)
        return binary, clear_value, variable.name


def log_gradient_curvilinear(bt: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return log10 horizontal gradient magnitude in K/m on a 2-D lat/lon grid."""
    temperature = np.asarray(bt, dtype=np.float64)
    valid = np.isfinite(temperature) & np.isfinite(lat) & np.isfinite(lon)

    # Prevent NaNs from spreading through np.gradient. Values restored below are
    # marked unusable; this does not alter the cloud mask or its thresholds.
    work = np.where(valid, temperature, 0.0)
    lat_rad = np.deg2rad(np.asarray(lat, dtype=np.float64))
    # This Pacific crop does not cross the longitude discontinuity.  Do not use
    # np.unwrap here: GOES rows contain NaNs outside the curved valid footprint,
    # and np.unwrap propagates a leading NaN through the remainder of that row.
    lon_rad = np.deg2rad(np.asarray(lon, dtype=np.float64))

    dt_di, dt_dj = np.gradient(work)
    dlat_di, dlat_dj = np.gradient(lat_rad)
    dlon_di, dlon_dj = np.gradient(lon_rad)
    cos_lat = np.cos(lat_rad)
    x_di = EARTH_RADIUS_M * cos_lat * dlon_di
    x_dj = EARTH_RADIUS_M * cos_lat * dlon_dj
    y_di = EARTH_RADIUS_M * dlat_di
    y_dj = EARTH_RADIUS_M * dlat_dj

    determinant = x_di * y_dj - x_dj * y_di
    with np.errstate(divide="ignore", invalid="ignore"):
        dtdx = (dt_di * y_dj - dt_dj * y_di) / determinant
        dtdy = (x_di * dt_dj - x_dj * dt_di) / determinant
        result = np.log10(np.hypot(dtdx, dtdy))

    good = valid & np.isfinite(result) & (np.abs(determinant) > 1.0)
    result = np.where(good, np.clip(result, LOG_GRAD_MIN, LOG_GRAD_MAX), LOG_GRAD_MIN)
    return result.astype(np.float32)


def create_output(path: Path, nt: int, lat: np.ndarray, lon: np.ndarray, compression: int) -> Dataset:
    ny, nx = lat.shape
    root = Dataset(path, "w", format="NETCDF4")
    root.createDimension("time", nt)
    root.createDimension("lat", ny)
    root.createDimension("lon", nx)

    time = root.createVariable("time", "f8", ("time",))
    time.units = TIME_UNITS
    time.calendar = "standard"
    time.standard_name = "time"

    # Legacy GOFLOW expects one-dimensional lat/lon. Keep those compatibility
    # coordinates and also retain the exact curvilinear coordinates.
    lat1 = root.createVariable("lat", "f4", ("lat",))
    lon1 = root.createVariable("lon", "f4", ("lon",))
    lat2 = root.createVariable("latitude", "f4", ("lat", "lon"), zlib=compression > 0,
                               complevel=compression, fill_value=np.float32(np.nan))
    lon2 = root.createVariable("longitude", "f4", ("lat", "lon"), zlib=compression > 0,
                               complevel=compression, fill_value=np.float32(np.nan))
    lat1[:] = np.nanmedian(lat, axis=1)
    lon1[:] = np.nanmedian(lon, axis=0)
    lat2[:] = lat
    lon2[:] = lon
    for variable in (lat1, lat2):
        variable.units = "degrees_north"
    for variable in (lon1, lon2):
        variable.units = "degrees_east"
    lat2.long_name = "exact GOES curvilinear pixel latitude"
    lon2.long_name = "exact GOES curvilinear pixel longitude"

    chunks = (1, min(ny, 256), min(nx, 256))
    common = dict(zlib=compression > 0, complevel=compression, shuffle=True, chunksizes=chunks)
    bt = root.createVariable("BT", "f4", ("time", "lat", "lon"),
                             fill_value=np.float32(np.nan), **common)
    gradient = root.createVariable("log_gradT", "f4", ("time", "lat", "lon"),
                                   fill_value=np.float32(np.nan), **common)
    mask = root.createVariable("mask", "u1", ("time", "lat", "lon"),
                               fill_value=np.uint8(255), **common)
    bt.units = "K"
    bt.long_name = "GOES-18 ABI Band 14 brightness temperature"
    gradient.units = "log10(K m-1)"
    gradient.long_name = "log10 magnitude of horizontal Band-14 brightness-temperature gradient"
    gradient.valid_min = np.float32(LOG_GRAD_MIN)
    gradient.valid_max = np.float32(LOG_GRAD_MAX)
    mask.units = "1"
    mask.flag_values = np.asarray([0, 1], dtype=np.uint8)
    mask.flag_meanings = "masked clear"

    root.title = "GOES-18 Band 14 and V6 daytime cloud mask prepared for GOFLOW"
    root.source = "GOES-18 downloader frames and V6 cloudmask output"
    root.note = "Mask thresholds/classes are unchanged; only the CLEAR class is encoded as binary 1."
    return root


def main() -> None:
    args = parse_args()
    if args.start and not re.fullmatch(r"\d{8}_\d{4}", args.start):
        raise SystemExit("--start must be YYYYMMDD_HHMM")
    if args.end and not re.fullmatch(r"\d{8}_\d{4}", args.end):
        raise SystemExit("--end must be YYYYMMDD_HHMM")
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"output exists: {args.output} (use --overwrite to replace it)")

    lat_path = args.indir / "grids" / "2km_lat.npy"
    lon_path = args.indir / "grids" / "2km_lon.npy"
    if not lat_path.exists() or not lon_path.exists():
        raise SystemExit(f"missing grid files: {lat_path} and/or {lon_path}")
    lat = np.asarray(np.load(lat_path), dtype=np.float32)
    lon = np.asarray(np.load(lon_path), dtype=np.float32)
    if lat.shape != lon.shape or lat.ndim != 2:
        raise SystemExit(f"latitude/longitude grids must be matching 2-D arrays; got {lat.shape} and {lon.shape}")

    sources = discover_sources(args.indir, args.start, args.end)
    masks = discover_masks(args.mask_dir)
    if not sources:
        raise SystemExit("no matching goes18_YYYYMMDD_HHMM.nc source files found")
    missing = sorted(set(sources) - set(masks))
    if missing:
        preview = ", ".join(missing[:10])
        more = f" and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise SystemExit(f"missing cloud masks for {len(missing)} source frames: {preview}{more}")

    pairs = [(stamp, sources[stamp], masks[stamp]) for stamp in sorted(sources)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    if partial.exists():
        partial.unlink()

    print(f"Preparing {len(pairs)} frames on grid {lat.shape[0]} x {lat.shape[1]}")
    print(f"Source: {args.indir}")
    print(f"Masks:  {args.mask_dir}")
    print(f"Output: {args.output}")

    root = create_output(partial, len(pairs), lat, lon, args.compression)
    try:
        clear_value_seen = None
        mask_variable_seen = None
        for index, (stamp, source, mask_path) in enumerate(pairs):
            bt, timestamp = read_c14(source, lat.shape)
            binary_mask, clear_value, mask_variable = read_binary_mask(mask_path, lat.shape, args.clear_value)
            if clear_value_seen is None:
                clear_value_seen = clear_value
                mask_variable_seen = mask_variable
                root.mask_source_variable = mask_variable
                root.mask_clear_class_value = clear_value
                print(f"Mask variable: {mask_variable}; CLEAR class value: {clear_value}")
            elif clear_value != clear_value_seen or mask_variable != mask_variable_seen:
                raise ValueError(f"mask metadata changed at {stamp}: {mask_variable}, clear={clear_value}")

            root.variables["time"][index] = timestamp
            root.variables["BT"][index] = bt
            root.variables["log_gradT"][index] = log_gradient_curvilinear(bt, lat, lon)
            root.variables["mask"][index] = binary_mask
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(pairs):
                print(f"[{index + 1:5d}/{len(pairs)}] {stamp}  clear={binary_mask.mean():.1%}", flush=True)
    except Exception:
        root.close()
        raise
    else:
        root.close()
        partial.replace(args.output)
        print(f"Finished: {args.output}")


if __name__ == "__main__":
    main()
