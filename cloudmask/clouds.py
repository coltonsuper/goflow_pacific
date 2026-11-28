#!/usr/bin/env python3
"""Fast GOES-18 downloader for the V6 cloud-mask pipeline.

Writes one ``goes18_YYYYMMDD_HHMM.nc`` per 10-minute frame with groups:
``1km`` (C03, C05), ``2km`` (C07, C11, C13, C14, C15), and
``cloud_mask`` (BCM). It also writes ``grids/2km_*.npy`` for run_mask.py.

Longitude inputs may use -180..180 or 0..360 notation. The default bounding
box ``-5 15 190 250`` is therefore latitude -5..15, longitude -170..-110.
The end time is exclusive.

For speed and size, C03/C05 are block-averaged to the 2 km mask grid before
writing. This is the same operation cloudmask.io.load_scene otherwise performs.
Use --native-1km-reflective only when native reflectances must be retained.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import s3fs
from netCDF4 import Dataset, date2num
from tqdm import tqdm

SATELLITE = "goes18"
PLATFORM = "G18"
S3_BUCKET = "noaa-goes18"
L1B_PREFIX = "ABI-L1b-RadF"
ACMF_PREFIX = "ABI-L2-ACMF"

# ABI has channels 1-16. The requested "17" was confirmed to mean channel 7.
BANDS = (3, 5, 7, 11, 13, 14, 15)
REFLECTIVE_BANDS = {3, 5}
DEFAULT_BBOX = (-5.0, 15.0, 190.0, 250.0)
DEFAULT_OUTPUT = "/project/pi_nicholas_pizzo_uri_edu/colton_goflow/goes"
TIME_UNITS = "seconds since 1970-01-01 00:00:00 UTC"
LOG = logging.getLogger("clouds")

_L1_RE = re.compile(
    r"OR_ABI-L1b-RadF-M\dC(?P<band>\d{2})_G18_"
    r"s(?P<start>\d{14})_e(?P<end>\d{14})_c(?P<created>\d{14})\.nc$"
)
_ACM_RE = re.compile(
    r"OR_ABI-L2-ACMF-M\d_G18_"
    r"s(?P<start>\d{14})_e(?P<end>\d{14})_c(?P<created>\d{14})\.nc$"
)


@dataclass(frozen=True)
class FrameSources:
    nominal_time: datetime
    band_keys: dict[int, str | None]
    cloud_mask_key: str | None


@dataclass
class CropSpec:
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int
    inside: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def row_slice(self):
        return slice(self.row_start, self.row_stop)

    @property
    def col_slice(self):
        return slice(self.col_start, self.col_stop)

    @property
    def shape(self):
        return self.inside.shape


def scalar(value, default=None):
    if value is None:
        return default
    return np.asarray(value).reshape(-1)[0].item()


def parse_goes_time(text: str) -> datetime:
    year, day = int(text[:4]), int(text[4:7])
    result = datetime(
        year, 1, 1, int(text[7:9]), int(text[9:11]), int(text[11:13]),
        int(text[13]) * 100_000, tzinfo=timezone.utc,
    )
    return result + timedelta(days=day - 1)


def parse_datetime(text: str) -> datetime:
    dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def normalize_longitude(value: float) -> float:
    return ((float(value) + 180.0) % 360.0) - 180.0


def normalize_bbox(values):
    lat_min, lat_max, lon_min, lon_max = map(float, values)
    if not -90.0 <= lat_min < lat_max <= 90.0:
        raise ValueError("latitude bounds must satisfy -90 <= min < max <= 90")
    lon_min, lon_max = normalize_longitude(lon_min), normalize_longitude(lon_max)
    if lon_min >= lon_max:
        raise ValueError("bounding boxes crossing the dateline are not supported")
    return lat_min, lat_max, lon_min, lon_max


def ten_minute_times(start: datetime, end: datetime):
    if start >= end:
        raise ValueError("start must be earlier than end")
    if start.second or start.microsecond or start.minute % 10:
        raise ValueError("start must fall on a 10-minute boundary")
    count = int((end - start).total_seconds() // 600)
    return [start + timedelta(minutes=10 * i) for i in range(count)]


def hour_range(start: datetime, end: datetime):
    current = start.replace(minute=0, second=0, microsecond=0)
    result = []
    while current < end:
        result.append(current)
        current += timedelta(hours=1)
    return result


def new_s3fs(max_connections=16):
    return s3fs.S3FileSystem(
        anon=True,
        default_block_size=4 * 1024 * 1024,
        default_fill_cache=False,
        config_kwargs={
            "connect_timeout": 15,
            "read_timeout": 120,
            "max_pool_connections": max_connections,
            "retries": {"max_attempts": 4, "mode": "adaptive"},
        },
    )


def list_with_retry(fs, path, retries=6):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            return fs.ls(path, detail=False)
        except FileNotFoundError:
            return []
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(30.0, 2.0 ** (attempt - 1)))
    raise RuntimeError(f"could not list {path}: {last_error}") from last_error


def archive_path(prefix, hour):
    day = hour.timetuple().tm_yday
    return f"{S3_BUCKET}/{prefix}/{hour.year}/{day:03d}/{hour.hour:02d}/"


def build_source_index(fs, times, list_workers):
    """List each hour/product once and select the nearest scan."""
    hours = hour_range(times[0], times[-1] + timedelta(minutes=10))
    requests = [(hour, prefix) for hour in hours for prefix in (L1B_PREFIX, ACMF_PREFIX)]
    listings = {}
    with ThreadPoolExecutor(max_workers=list_workers) as pool:
        futures = {
            pool.submit(list_with_retry, fs, archive_path(prefix, hour)): (hour, prefix)
            for hour, prefix in requests
        }
        for future in tqdm(as_completed(futures), total=len(futures),
                           desc="Indexing NOAA archive", unit="hour-product"):
            listings[futures[future]] = future.result()

    l1_by_hour, acm_by_hour = {}, {}
    for hour in hours:
        by_band = {band: [] for band in BANDS}
        for key in listings[(hour, L1B_PREFIX)]:
            match = _L1_RE.search(Path(key).name)
            if match and int(match.group("band")) in by_band:
                band = int(match.group("band"))
                by_band[band].append((parse_goes_time(match.group("start")), key))
        l1_by_hour[hour] = by_band
        masks = []
        for key in listings[(hour, ACMF_PREFIX)]:
            match = _ACM_RE.search(Path(key).name)
            if match:
                masks.append((parse_goes_time(match.group("start")), key))
        acm_by_hour[hour] = masks

    def closest(candidates, target):
        if not candidates:
            return None
        scan_time, key = min(candidates, key=lambda item: abs(item[0] - target))
        return key if abs((scan_time - target).total_seconds()) <= 300 else None

    result = []
    for nominal in times:
        hour = nominal.replace(minute=0, second=0, microsecond=0)
        keys = {band: closest(l1_by_hour[hour][band], nominal) for band in BANDS}
        result.append(FrameSources(nominal, keys, closest(acm_by_hour[hour], nominal)))
    return result


def open_h5_with_retry(fs, key, operation, retries=6):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with fs.open(key, "rb", block_size=4 * 1024 * 1024,
                         cache_type="none") as stream:
                with h5py.File(stream, "r") as dataset:
                    return operation(dataset)
        except Exception as exc:
            last_error = exc
            try:
                fs.invalidate_cache(key)
            except Exception:
                pass
            if attempt < retries:
                time.sleep(min(60.0, 2.0 ** (attempt - 1)))
    raise RuntimeError(f"read failed after {retries} attempts: {key}: {last_error}") from last_error


def fixed_grid_to_latlon(x_rad, y_rad, projection):
    lon0 = np.deg2rad(float(projection["longitude_of_projection_origin"]))
    r_eq, r_pol = float(projection["semi_major_axis"]), float(projection["semi_minor_axis"])
    height = float(projection["perspective_point_height"]) + r_eq
    x, y = np.meshgrid(x_rad, y_rad)
    sin_x, cos_x, sin_y, cos_y = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    a = sin_x**2 + cos_x**2 * (cos_y**2 + (r_eq / r_pol) ** 2 * sin_y**2)
    b, c = -2 * height * cos_x * cos_y, height**2 - r_eq**2
    with np.errstate(invalid="ignore"):
        distance = (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)
        sx, sy, sz = distance * cos_x * cos_y, -distance * sin_x, distance * cos_x * sin_y
        lat = np.rad2deg(np.arctan2((r_eq / r_pol) ** 2 * sz,
                                    np.sqrt((height - sx) ** 2 + sy**2)))
        lon = np.rad2deg(lon0 - np.arctan2(sy, height - sx))
    return lat, lon


def build_crop(fs, template_key, bbox):
    def geometry(dataset):
        def coordinate(name):
            var = dataset[name]
            return (var[:].astype(np.float64)
                    * float(scalar(var.attrs.get("scale_factor"), 1.0))
                    + float(scalar(var.attrs.get("add_offset"), 0.0)))
        projection = {key: scalar(value)
                      for key, value in dataset["goes_imager_projection"].attrs.items()}
        return coordinate("x"), coordinate("y"), projection

    x, y, projection = open_h5_with_retry(fs, template_key, geometry)
    lat, lon = fixed_grid_to_latlon(x, y, projection)
    lat_min, lat_max, lon_min, lon_max = bbox
    inside_full = (np.isfinite(lat) & np.isfinite(lon)
                   & (lat >= lat_min) & (lat <= lat_max)
                   & (lon >= lon_min) & (lon <= lon_max))
    if not inside_full.any():
        raise ValueError(f"bounding box {bbox} misses the GOES-18 disk")
    rows = np.flatnonzero(inside_full.any(axis=1))
    cols = np.flatnonzero(inside_full.any(axis=0))
    rs, cs = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    inside = inside_full[rs, cs]
    cropped_lat, cropped_lon = lat[rs, cs].astype(np.float32), lon[rs, cs].astype(np.float32)
    cropped_lat[~inside] = np.nan
    cropped_lon[~inside] = np.nan
    return CropSpec(int(rs.start), int(rs.stop), int(cs.start), int(cs.stop),
                    inside, cropped_lat, cropped_lon)


def atomic_save_npy(path, values):
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("wb") as stream:
        np.save(stream, values)
    partial.replace(path)


def write_grids(output_dir, crop):
    from global_land_mask import globe

    grid_dir = output_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_npy(grid_dir / "2km_lat.npy", crop.lat)
    atomic_save_npy(grid_dir / "2km_lon.npy", crop.lon)
    valid = crop.inside & np.isfinite(crop.lat) & np.isfinite(crop.lon)
    ocean = np.zeros(crop.shape, dtype=np.uint8)
    ocean[valid] = globe.is_ocean(crop.lat[valid], crop.lon[valid]).astype(np.uint8)
    atomic_save_npy(grid_dir / "2km_ocean_mask.npy", ocean)


def block_mean_2x2(values):
    ny, nx = values.shape
    if ny % 2 or nx % 2:
        raise ValueError(f"1 km crop shape {values.shape} is not divisible by 2")
    return values.reshape(ny // 2, 2, nx // 2, 2).mean(axis=(1, 3))


# Per-process state: h5py serializes threads, so separate processes provide real
# parallel HDF5 range reads from S3.
_CROP = None
_OUTPUT = None
_COMPRESSION = 1
_NATIVE_1KM = False
_OVERWRITE = False
_READ_RETRIES = 6
_FS = None


def init_worker(crop, output, compression, native_1km, overwrite, read_retries):
    global _CROP, _OUTPUT, _COMPRESSION, _NATIVE_1KM, _OVERWRITE, _READ_RETRIES, _FS
    _CROP, _OUTPUT = crop, Path(output)
    _COMPRESSION, _NATIVE_1KM = compression, native_1km
    _OVERWRITE, _READ_RETRIES, _FS = overwrite, read_retries, None


def worker_fs():
    global _FS
    if _FS is None:
        _FS = new_s3fs(max_connections=4)
    return _FS


def read_band(key, band):
    factor = 2 if band in REFLECTIVE_BANDS else 1
    rows = slice(_CROP.row_start * factor, _CROP.row_stop * factor)
    cols = slice(_CROP.col_start * factor, _CROP.col_stop * factor)

    def operation(dataset):
        stored_band = int(scalar(dataset["band_id"][()]))
        if stored_band != band:
            raise ValueError(f"expected C{band:02d}, found C{stored_band:02d}")
        variable = dataset["Rad"]
        packed = variable[rows, cols]
        fill = scalar(variable.attrs.get("_FillValue"), None)
        invalid = packed == fill if fill is not None else np.zeros(packed.shape, bool)
        radiance = (packed.astype(np.float32)
                    * float(scalar(variable.attrs.get("scale_factor"), 1.0))
                    + float(scalar(variable.attrs.get("add_offset"), 0.0)))
        radiance[invalid] = np.nan
        if band in REFLECTIVE_BANDS:
            # satellites.py expects GOES reflectance in percent.
            values = float(scalar(dataset["kappa0"][()])) * radiance * 100.0
        else:
            fk1, fk2 = float(scalar(dataset["planck_fk1"][()])), float(scalar(dataset["planck_fk2"][()]))
            bc1, bc2 = float(scalar(dataset["planck_bc1"][()])), float(scalar(dataset["planck_bc2"][()]))
            with np.errstate(divide="ignore", invalid="ignore"):
                values = (fk2 / np.log(fk1 / radiance + 1.0) - bc1) / bc2
        return values.astype(np.float32, copy=False)

    values = open_h5_with_retry(worker_fs(), key, operation, _READ_RETRIES)
    if band in REFLECTIVE_BANDS and not _NATIVE_1KM:
        values = block_mean_2x2(values).astype(np.float32, copy=False)
    mask = (_CROP.inside if values.shape == _CROP.shape else
            np.repeat(np.repeat(_CROP.inside, 2, axis=0), 2, axis=1))
    values[~mask] = np.nan
    return values


def read_cloud_mask(key):
    if key is None:
        return np.full(_CROP.shape, 255, dtype=np.uint8)

    def operation(dataset):
        variable = dataset["BCM"]
        values = np.asarray(variable[..., _CROP.row_slice, _CROP.col_slice]).squeeze()
        if values.shape != _CROP.shape:
            raise ValueError(f"BCM shape {values.shape} does not match {_CROP.shape}")
        fill = scalar(variable.attrs.get("_FillValue"), None)
        numeric = values.astype(np.float32)
        if fill is not None:
            numeric[values == fill] = np.nan
        output = np.full(values.shape, 255, dtype=np.uint8)
        valid = np.isfinite(numeric) & (numeric >= 0) & (numeric <= 254)
        output[valid] = numeric[valid].astype(np.uint8)
        return output

    result = open_h5_with_retry(worker_fs(), key, operation, _READ_RETRIES)
    result[~_CROP.inside] = 255
    return result


def create_group(root, name, frame_time, shape):
    group = root.createGroup(name)
    group.createDimension("time", 1)
    group.createDimension("y", shape[0])
    group.createDimension("x", shape[1])
    time_var = group.createVariable("time", "f8", ("time",))
    time_var.units, time_var.calendar = TIME_UNITS, "standard"
    time_var[0] = date2num(frame_time, TIME_UNITS, calendar="standard")
    return group


def write_float(group, name, values, units):
    variable = group.createVariable(
        name, "f4", ("time", "y", "x"),
        zlib=_COMPRESSION > 0, complevel=_COMPRESSION, shuffle=True,
        chunksizes=(1, min(256, values.shape[0]), min(256, values.shape[1])),
        fill_value=np.float32(np.nan),
    )
    variable.units = units
    variable[0] = values


def output_path(frame_time):
    return _OUTPUT / f"{SATELLITE}_{frame_time:%Y%m%d_%H%M}.nc"


def has_c11(path):
    """True when an existing processed frame is ready for night-patch staging."""
    with Dataset(str(path), "r") as root:
        return "2km" in root.groups and "C11" in root.groups["2km"].variables


def augment_c11(destination, frame):
    """Add only C11 to an existing six-band frame, avoiding a full redownload."""
    key = frame.band_keys[11]
    if key is None:
        return "ok-missing", destination.name
    values = read_band(key, 11)
    with Dataset(str(destination), "r+") as root:
        group = root.groups["2km"]
        if "C11" not in group.variables:
            write_float(group, "C11", values, "K")
        root.requested_bands = ",".join(map(str, BANDS))
        root.c11_augmented = "true"
    return "augment", destination.name


def write_frame(frame):
    destination = output_path(frame.nominal_time)
    if destination.exists() and not _OVERWRITE:
        if has_c11(destination):
            return "skip", destination.name
        return augment_c11(destination, frame)
    missing = [band for band, key in frame.band_keys.items() if key is None]
    values = {}
    for band in BANDS:
        key = frame.band_keys[band]
        if key is None:
            shape = (_CROP.shape[0] * 2, _CROP.shape[1] * 2) if (
                band in REFLECTIVE_BANDS and _NATIVE_1KM) else _CROP.shape
            values[band] = np.full(shape, np.nan, dtype=np.float32)
        else:
            values[band] = read_band(key, band)
    cloud_mask = read_cloud_mask(frame.cloud_mask_key)

    partial = destination.with_suffix(".nc.partial")
    with Dataset(str(partial), "w", format="NETCDF4") as root:
        root.satellite, root.platform = SATELLITE, PLATFORM
        root.nominal_time_utc = frame.nominal_time.isoformat()
        root.requested_bands = ",".join(map(str, BANDS))
        root.missing_bands = ",".join(map(str, missing))
        root.reflective_grid = "native_1km" if _NATIVE_1KM else "block_mean_2km"

        group = create_group(root, "1km", frame.nominal_time, values[3].shape)
        write_float(group, "C03", values[3], "%")
        write_float(group, "C05", values[5], "%")

        group = create_group(root, "2km", frame.nominal_time, _CROP.shape)
        for band in (7, 11, 13, 14, 15):
            write_float(group, f"C{band:02d}", values[band], "K")

        group = create_group(root, "cloud_mask", frame.nominal_time, _CROP.shape)
        variable = group.createVariable(
            "BCM", "u1", ("time", "y", "x"),
            zlib=_COMPRESSION > 0, complevel=_COMPRESSION, shuffle=True,
            chunksizes=(1, min(256, _CROP.shape[0]), min(256, _CROP.shape[1])),
            fill_value=np.uint8(255),
        )
        variable.units = "1"
        variable.flag_values = np.array([0, 1], dtype=np.uint8)
        variable.flag_meanings = "clear cloud"
        variable[0] = cloud_mask

    partial.replace(destination)
    return ("ok" if not missing else "ok-missing"), destination.name


def process_frames(frames, crop, output_dir, args):
    pending, failures = list(frames), {}
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker,
        initargs=(crop, str(output_dir), args.compression,
                  args.native_1km_reflective, args.overwrite, args.read_retries),
    ) as pool:
        for attempt in range(1, args.frame_retries + 2):
            futures = {pool.submit(write_frame, frame): frame for frame in pending}
            failed, failures = [], {}
            counts = {"ok": 0, "augment": 0, "skip": 0, "missing": 0}
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc=f"Writing frames ({attempt}/{args.frame_retries + 1})",
                               unit="frame"):
                frame = futures[future]
                try:
                    status, _ = future.result()
                    counts["missing" if status == "ok-missing" else status] += 1
                except Exception as exc:
                    failed.append(frame)
                    failures[frame.nominal_time] = str(exc)
            LOG.info("Attempt %d: %d complete, %d augmented with C11, "
                     "%d archive-gap, %d skipped, %d failed",
                     attempt, counts["ok"], counts["augment"], counts["missing"],
                     counts["skip"], len(failed))
            if not failed:
                return
            pending = failed
    examples = "\n".join(f"  {dt.isoformat()}: {error}"
                         for dt, error in list(failures.items())[:10])
    raise RuntimeError(f"{len(pending)} frames failed after retries:\n{examples}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True,
                        help="first UTC frame: YYYY-MM-DD or ISO timestamp")
    parser.add_argument("--end-date", required=True,
                        help="exclusive UTC end: YYYY-MM-DD or ISO timestamp")
    parser.add_argument("--bbox", type=float, nargs=4, default=DEFAULT_BBOX,
                        metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    parser.add_argument("--list-workers", type=int, default=32)
    parser.add_argument("--compression", type=int, choices=range(10), default=1)
    parser.add_argument("--read-retries", type=int, default=6)
    parser.add_argument("--frame-retries", type=int, default=3)
    parser.add_argument("--native-1km-reflective", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    start, end = parse_datetime(args.start_date), parse_datetime(args.end_date)
    times = ten_minute_times(start, end)
    if not times:
        parser.error("the interval contains no 10-minute frames")
    bbox = normalize_bbox(args.bbox)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.workers < 1 or args.list_workers < 1:
        parser.error("worker counts must be positive")

    LOG.info("Bands: %s", ", ".join(map(str, BANDS)))
    LOG.info("Frames: %d at 10-minute cadence; end is exclusive", len(times))
    LOG.info("Bounding box: lat %.2f..%.2f, lon %.2f..%.2f", *bbox)
    LOG.info("Output: %s", output_dir)
    LOG.info("Parallelism: %d frame processes, %d listing threads",
             args.workers, args.list_workers)

    fs = new_s3fs(max(32, args.list_workers))
    frames = build_source_index(fs, times, args.list_workers)
    template_key = next((frame.band_keys[14] for frame in frames
                         if frame.band_keys[14]), None)
    if template_key is None:
        raise RuntimeError("no GOES-18 C14 file was found in the requested period")
    crop = build_crop(fs, template_key, bbox)
    write_grids(output_dir, crop)
    LOG.info("2 km crop: %dx%d, %d valid pixels", crop.shape[0], crop.shape[1],
             int(crop.inside.sum()))

    missing_bands = sum(key is None for frame in frames for key in frame.band_keys.values())
    missing_masks = sum(frame.cloud_mask_key is None for frame in frames)
    if missing_bands:
        LOG.warning("%d missing band/frame entries will be NaN", missing_bands)
    if missing_masks:
        LOG.warning("%d missing operational masks will be unavailable", missing_masks)

    pixels = crop.shape[0] * crop.shape[1]
    bytes_per_frame = pixels * (7 * 4 + 1)
    if args.native_1km_reflective:
        bytes_per_frame += pixels * 2 * 3 * 4
    LOG.info("Approximate uncompressed output: %.1f GiB", bytes_per_frame * len(frames) / 2**30)

    process_frames(frames, crop, output_dir, args)
    LOG.info("Done: %d V6-compatible frames", len(frames))


if __name__ == "__main__":
    main()
