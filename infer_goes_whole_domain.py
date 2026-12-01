#!/usr/bin/env python3
"""Run GOFLOW on a prepared full-domain GOES time series.

This is a streaming replacement for the satellite portion of
``inf_llc_stage1.py``.  It removes the hard-coded spatial crop, uses three
frames separated by a configurable number of source records, pads dimensions
to multiples of 16 for the U-Net, applies the center frame's existing cloud
mask, and writes each prediction immediately.

For 10-minute source data, ``--frame-stride 72`` gives GOFLOW inputs at
``t - 12 h``, ``t``, and ``t + 12 h``.  ``--output-step 1`` predicts every
10 minutes.  A resumable ``.partial`` file is retained if the job stops.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from netCDF4 import Dataset

from goflow_core import initialize_model, load_model


LOG_GRAD_MIN = -19.0
LOG_GRAD_MAX = 0.0
UNET_MULTIPLE = 16
EARTH_RADIUS_M = 6_371_000.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="prepared GOFLOW input NetCDF")
    p.add_argument("--model-file", type=Path, required=True, help="trained GOFLOW checkpoint")
    p.add_argument("--output", type=Path, required=True, help="prediction NetCDF")
    p.add_argument("--frame-stride", type=int, default=72,
                   help="records between the three inputs (72 = 12 h for 10-min data)")
    p.add_argument("--output-step", type=int, default=1,
                   help="center-record increment (1 predicts every source record)")
    p.add_argument("--nbase", type=int, default=16)
    p.add_argument("--no-inp-norm", action="store_true",
                   help="disable input BatchNorm only for a legacy checkpoint trained without it")
    p.add_argument("--cuda", type=int, default=0)
    p.add_argument("--compression", type=int, default=2, choices=range(0, 10))
    p.add_argument("--sync-every", type=int, default=5,
                   help="flush the partial output after this many predictions")
    p.add_argument("--tile-size", type=int, default=0,
                   help="0 runs the padded full domain; use e.g. 512 after a GPU OOM")
    p.add_argument("--tile-halo", type=int, default=64,
                   help="context pixels around each output tile")
    p.add_argument("--derived", action="store_true",
                   help="also write vorticity, divergence, and strain (substantially larger output)")
    p.add_argument("--allow-cpu", action="store_true", help="permit very slow CPU inference")
    p.add_argument("--overwrite", action="store_true", help="replace output and any partial output")
    return p.parse_args()


def validate_source(path: Path) -> tuple[int, int, int]:
    with Dataset(path, "r") as src:
        for name in ("time", "BT", "log_gradT", "mask"):
            if name not in src.variables:
                raise ValueError(f"{path} is missing required variable {name!r}")
        shape = src.variables["log_gradT"].shape
        if len(shape) != 3:
            raise ValueError(f"log_gradT must be [time,y,x], found {shape}")
        if src.variables["BT"].shape != shape or src.variables["mask"].shape != shape:
            raise ValueError("BT, log_gradT, and mask shapes do not match")
        return shape


def normalized_frame(variable, index: int) -> np.ndarray:
    values = np.ma.filled(variable[index], LOG_GRAD_MIN).astype(np.float32)
    values[~np.isfinite(values)] = LOG_GRAD_MIN
    values = np.clip(values, LOG_GRAD_MIN, LOG_GRAD_MAX)
    return (values - LOG_GRAD_MIN) / (LOG_GRAD_MAX - LOG_GRAD_MIN)


def pad_to_unet(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    height, width = x.shape[-2:]
    pad_h = (-height) % UNET_MULTIPLE
    pad_w = (-width) % UNET_MULTIPLE
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if pad_h or pad_w:
        x = F.pad(x, (left, right, top, bottom), mode="replicate")
    return x, (top, bottom, left, right)


def predict_array(model: torch.nn.Module, frames: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(frames[None])).to(device)
    x, (top, _bottom, left, _right) = pad_to_unet(x)
    height, width = frames.shape[-2:]
    with torch.inference_mode():
        y = model(x)
    return y[0, :, top:top + height, left:left + width].float().cpu().numpy()


def predict_tiled(
    model: torch.nn.Module,
    frames: np.ndarray,
    device: torch.device,
    tile_size: int,
    halo: int,
) -> np.ndarray:
    """Predict non-overlapping cores, each with surrounding context."""
    if tile_size <= 2 * halo:
        raise ValueError("--tile-size must be greater than twice --tile-halo")
    _, ny, nx = frames.shape
    output = np.empty((2, ny, nx), dtype=np.float32)
    for y0 in range(0, ny, tile_size):
        y1 = min(y0 + tile_size, ny)
        sy0, sy1 = max(0, y0 - halo), min(ny, y1 + halo)
        for x0 in range(0, nx, tile_size):
            x1 = min(x0 + tile_size, nx)
            sx0, sx1 = max(0, x0 - halo), min(nx, x1 + halo)
            tile_prediction = predict_array(model, frames[:, sy0:sy1, sx0:sx1], device)
            output[:, y0:y1, x0:x1] = tile_prediction[
                :, y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0
            ]
    return output


def copy_attributes(source, target, names: tuple[str, ...]) -> None:
    for name in names:
        if name in source.ncattrs():
            target.setncattr(name, source.getncattr(name))


def create_output(
    partial: Path,
    src: Dataset,
    ny: int,
    nx: int,
    args: argparse.Namespace,
    centers: list[int],
) -> Dataset:
    dst = Dataset(partial, "w", format="NETCDF4")
    dst.createDimension("time", None)
    dst.createDimension("lat", ny)
    dst.createDimension("lon", nx)

    time = dst.createVariable("time", "f8", ("time",))
    copy_attributes(src.variables["time"], time, ("units", "calendar", "standard_name", "long_name"))

    for name in ("lat", "lon"):
        if name in src.variables:
            source = src.variables[name]
            target = dst.createVariable(name, "f4", source.dimensions)
            target[:] = source[:]
            copy_attributes(source, target, ("units", "standard_name", "long_name"))
    for name in ("latitude", "longitude"):
        if name in src.variables:
            source = src.variables[name]
            target = dst.createVariable(
                name, "f4", source.dimensions, zlib=args.compression > 0,
                complevel=args.compression, fill_value=np.float32(np.nan),
            )
            target[:] = source[:]
            copy_attributes(source, target, ("units", "standard_name", "long_name"))

    chunks = (1, min(ny, 128), min(nx, 256))
    options = dict(
        zlib=args.compression > 0,
        complevel=args.compression,
        shuffle=True,
        chunksizes=chunks,
        fill_value=np.float32(np.nan),
    )
    for name, long_name in (
        ("U", "GOFLOW inferred eastward surface velocity"),
        ("V", "GOFLOW inferred northward surface velocity"),
    ):
        variable = dst.createVariable(name, "f4", ("time", "lat", "lon"), **options)
        variable.units = "m s-1"
        variable.long_name = long_name
    if args.derived:
        for name in ("Vorticity", "Divergence", "Strain"):
            variable = dst.createVariable(name, "f4", ("time", "lat", "lon"), **options)
            variable.units = "s-1"
    mask = dst.createVariable(
        "mask", "u1", ("time", "lat", "lon"),
        zlib=args.compression > 0, complevel=args.compression, shuffle=True,
        chunksizes=chunks, fill_value=np.uint8(255),
    )
    mask.flag_values = np.asarray([0, 1], dtype=np.uint8)
    mask.flag_meanings = "masked clear"

    dst.title = "Whole-domain GOFLOW inference from GOES-18 Band 14 gradients"
    dst.input_file = str(args.input)
    dst.model_checkpoint = str(args.model_file)
    dst.frame_stride_records = args.frame_stride
    dst.output_step_records = args.output_step
    dst.input_frame_offsets = f"{-args.frame_stride},0,{args.frame_stride} records"
    dst.mask_convention = "Predictions are NaN where the center-frame mask is not 1."
    dst.tile_size = args.tile_size
    dst.tile_halo = args.tile_halo if args.tile_size else 0
    dst.input_batch_normalization = "disabled" if args.no_inp_norm else "enabled"
    dst.derived_fields_written = "true" if args.derived else "false"
    dst.completed_predictions = 0
    dst.expected_predictions = len(centers)
    return dst


def resume_output(
    partial: Path,
    args: argparse.Namespace,
    expected: int,
    ny: int,
    nx: int,
) -> tuple[Dataset, int]:
    dst = Dataset(partial, "r+")
    if str(getattr(dst, "input_file", "")) != str(args.input):
        dst.close()
        raise ValueError("partial output was created from a different input file")
    if str(getattr(dst, "model_checkpoint", "")) != str(args.model_file):
        dst.close()
        raise ValueError("partial output was created with a different model checkpoint")
    if int(getattr(dst, "frame_stride_records", -1)) != args.frame_stride:
        dst.close()
        raise ValueError("partial output used a different --frame-stride")
    if int(getattr(dst, "output_step_records", -1)) != args.output_step:
        dst.close()
        raise ValueError("partial output used a different --output-step")
    expected_norm = "disabled" if args.no_inp_norm else "enabled"
    if str(getattr(dst, "input_batch_normalization", "")) != expected_norm:
        dst.close()
        raise ValueError("partial output used a different input-normalization setting")
    expected_derived = "true" if args.derived else "false"
    if str(getattr(dst, "derived_fields_written", "")) != expected_derived:
        dst.close()
        raise ValueError("partial output used a different --derived setting")
    if dst.variables["U"].shape[1:] != (ny, nx):
        dst.close()
        raise ValueError("partial output spatial shape does not match input")
    completed = int(getattr(dst, "completed_predictions", 0))
    if completed > expected:
        dst.close()
        raise ValueError("partial output contains more records than this run expects")
    return dst, completed


def coordinate_derivatives(field: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return eastward and northward derivatives on the curvilinear grid."""
    values = np.asarray(field, dtype=np.float64)
    lat_rad = np.deg2rad(np.asarray(lat, dtype=np.float64))
    # The Pacific crop does not cross the longitude discontinuity.  Avoid
    # np.unwrap because NaNs outside the curved GOES footprint propagate across
    # an entire row and invalidate otherwise usable derivatives.
    lon_rad = np.deg2rad(np.asarray(lon, dtype=np.float64))
    df_di, df_dj = np.gradient(values)
    dlat_di, dlat_dj = np.gradient(lat_rad)
    dlon_di, dlon_dj = np.gradient(lon_rad)
    x_di = EARTH_RADIUS_M * np.cos(lat_rad) * dlon_di
    x_dj = EARTH_RADIUS_M * np.cos(lat_rad) * dlon_dj
    y_di = EARTH_RADIUS_M * dlat_di
    y_dj = EARTH_RADIUS_M * dlat_dj
    determinant = x_di * y_dj - x_dj * y_di
    with np.errstate(divide="ignore", invalid="ignore"):
        dfdx = (df_di * y_dj - df_dj * y_di) / determinant
        dfdy = (x_di * df_dj - x_dj * df_di) / determinant
    invalid = ~np.isfinite(dfdx) | ~np.isfinite(dfdy) | (np.abs(determinant) <= 1.0)
    dfdx[invalid] = np.nan
    dfdy[invalid] = np.nan
    return dfdx.astype(np.float32), dfdy.astype(np.float32)


def derived_fields(uv: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    du_dx, du_dy = coordinate_derivatives(uv[0], lat, lon)
    dv_dx, dv_dy = coordinate_derivatives(uv[1], lat, lon)
    vorticity = dv_dx - du_dy
    divergence = du_dx + dv_dy
    strain = np.hypot(du_dx - dv_dy, dv_dx + du_dy)
    return vorticity, divergence, strain


def main() -> None:
    args = parse_args()
    if args.frame_stride < 1 or args.output_step < 1:
        raise SystemExit("--frame-stride and --output-step must be positive")
    if args.sync_every < 1:
        raise SystemExit("--sync-every must be positive")
    if not args.input.exists():
        raise SystemExit(f"input file not found: {args.input}")
    if not args.model_file.exists():
        raise SystemExit(f"model checkpoint not found: {args.model_file}")

    nt, ny, nx = validate_source(args.input)
    centers = list(range(args.frame_stride, nt - args.frame_stride, args.output_step))
    if not centers:
        raise SystemExit(f"not enough records ({nt}) for frame stride {args.frame_stride}")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda}")
        torch.cuda.set_device(args.cuda)
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise SystemExit("CUDA GPU not available; request a GPU node or pass --allow-cpu")

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(args.cuda)}")
    print(f"Input: {nt} records on {ny} x {nx}")
    print(f"Predictions: {len(centers)}; centers {centers[0]}..{centers[-1]}")
    print(f"Temporal inputs: center +/- {args.frame_stride} records")
    print(f"Mode: {'full-domain padded' if args.tile_size == 0 else f'tiled {args.tile_size} with halo {args.tile_halo}'}")

    model = initialize_model(
        3, 2, model_name="unet", nbase=args.nbase,
        device=device, inp_norm=not args.no_inp_norm,
    )
    model = load_model(model, str(args.model_file), device)
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    if args.overwrite:
        args.output.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    elif args.output.exists():
        raise SystemExit(f"finished output already exists: {args.output}")

    with Dataset(args.input, "r") as src:
        if partial.exists():
            dst, completed = resume_output(partial, args, len(centers), ny, nx)
            print(f"Resuming after {completed} completed predictions")
        else:
            dst = create_output(partial, src, ny, nx, args, centers)
            completed = 0

        if args.derived:
            if "latitude" not in src.variables or "longitude" not in src.variables:
                dst.close()
                raise ValueError("--derived requires 2-D latitude and longitude variables")
            latitude = np.asarray(src.variables["latitude"][:], dtype=np.float32)
            longitude = np.asarray(src.variables["longitude"][:], dtype=np.float32)
        else:
            latitude = longitude = None

        try:
            gradient_var = src.variables["log_gradT"]
            mask_var = src.variables["mask"]
            time_var = src.variables["time"]
            for output_index in range(completed, len(centers)):
                center = centers[output_index]
                frames = np.stack(
                    [
                        normalized_frame(gradient_var, center - args.frame_stride),
                        normalized_frame(gradient_var, center),
                        normalized_frame(gradient_var, center + args.frame_stride),
                    ],
                    axis=0,
                )
                if args.tile_size:
                    uv = predict_tiled(model, frames, device, args.tile_size, args.tile_halo)
                else:
                    try:
                        uv = predict_array(model, frames, device)
                    except torch.cuda.OutOfMemoryError as exc:
                        torch.cuda.empty_cache()
                        raise RuntimeError(
                            "full-domain inference exceeded GPU memory; rerun with --tile-size 512 --tile-halo 64"
                        ) from exc

                clear = np.ma.filled(mask_var[center], 0) == 1
                masked_uv = np.where(clear[None], uv, np.nan).astype(np.float32)
                dst.variables["time"][output_index] = time_var[center]
                dst.variables["U"][output_index] = masked_uv[0]
                dst.variables["V"][output_index] = masked_uv[1]
                dst.variables["mask"][output_index] = clear.astype(np.uint8)

                if args.derived:
                    vorticity, divergence, strain = derived_fields(uv, latitude, longitude)
                    dst.variables["Vorticity"][output_index] = np.where(clear, vorticity, np.nan)
                    dst.variables["Divergence"][output_index] = np.where(clear, divergence, np.nan)
                    dst.variables["Strain"][output_index] = np.where(clear, strain, np.nan)

                dst.completed_predictions = output_index + 1
                if (output_index + 1) % args.sync_every == 0 or output_index + 1 == len(centers):
                    dst.sync()
                print(
                    f"[{output_index + 1:5d}/{len(centers)}] center={center:4d} "
                    f"clear={clear.mean():.1%}",
                    flush=True,
                )
        finally:
            dst.close()

    with Dataset(partial, "r") as check:
        completed = int(check.getncattr("completed_predictions"))
    if completed != len(centers):
        raise RuntimeError(f"partial output is incomplete: {partial}")
    partial.replace(args.output)
    print(f"Finished: {args.output}")


if __name__ == "__main__":
    main()
