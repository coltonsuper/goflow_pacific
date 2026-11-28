#!/usr/bin/env python3
"""Create a three-panel relative-vorticity video for a GOFLOW ROMS test region.

The 2x2 panels compare raw ROMS vorticity against stage 0 inference on the top
row, and raw ROMS against stage 1 inference on the bottom row. Each GOFLOW test
export must contain U_out, V_out, and preferably roms_time_index.

Velocity components are assumed to be eastward/northward (m s-1). Vorticity is
computed on the ROMS lon_rho/lat_rho grid with the local coordinate Jacobian.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from netCDF4 import Dataset
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roms-file", required=True, help="Original ROMS NetCDF containing U, V, lon_rho, and lat_rho")
    p.add_argument("--stage0-test-file", required=True, help="GOFLOW test export from the stage 0 checkpoint")
    p.add_argument("--stage1-test-file", required=True, help="GOFLOW test export from the stage 1 checkpoint")
    p.add_argument("--output", default="roms_test_relative_vorticity.mp4", help="Output MP4 path")
    p.add_argument("--roms-u", default="U", help="Zonal velocity variable in source ROMS file")
    p.add_argument("--roms-v", default="V", help="Meridional velocity variable in source ROMS file")
    p.add_argument("--target-u", default="U_inp", help="Target zonal velocity in GOFLOW test export")
    p.add_argument("--target-v", default="V_inp", help="Target meridional velocity in GOFLOW test export")
    p.add_argument("--pred-u", default="U_out", help="Predicted zonal velocity in GOFLOW test export")
    p.add_argument("--pred-v", default="V_out", help="Predicted meridional velocity in GOFLOW test export")
    p.add_argument("--lon-var", default="lon_rho", help="Longitude variable in source ROMS file")
    p.add_argument("--lat-var", default="lat_rho", help="Latitude variable in source ROMS file")
    p.add_argument("--region", nargs=4, type=int, metavar=("Y0", "Y1", "X0", "X1"),
                   help="Test crop in ROMS array indices (half-open), e.g. --region 128 384 512 768")
    p.add_argument("--regions-file", help="JSON used during spatial training; accepts a boxes/regions list")
    p.add_argument("--fold", type=int, help="Held-out fold number in --regions-file (zero-based)")
    p.add_argument("--roms-start", type=int, default=0,
                   help="First raw ROMS time record for test sample 0; used when samples are sequential")
    p.add_argument("--roms-indices", help="Optional comma-separated or text-file list mapping each test sample to a ROMS time index")
    p.add_argument("--stride", type=int, default=1, help="Render every Nth test sample")
    p.add_argument("--fps", type=int, default=8, help="Output video frame rate")
    p.add_argument("--vmax", type=float, default=None,
                   help="Fixed symmetric color limit in s-1; otherwise estimated from up to 32 samples")
    p.add_argument("--dpi", type=int, default=100, help="Video frame resolution; lower values render faster")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="Device for vorticity derivatives; auto uses CUDA when available")
    p.add_argument("--threads", type=int, default=8, help="FFmpeg encoding threads")
    return p.parse_args()


def get_region(args: argparse.Namespace, ny: int, nx: int, target_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    if args.regions_file:
        if args.fold is None:
            raise ValueError("Pass --fold when using --regions-file.")
        with open(args.regions_file, encoding="utf-8") as f:
            payload = json.load(f)
        boxes = payload.get("boxes", payload.get("regions")) if isinstance(payload, dict) else payload
        if boxes is None or not 0 <= args.fold < len(boxes):
            raise ValueError(f"Invalid fold {args.fold} for {args.regions_file}.")
        y0, y1, x0, x1 = (int(v) for v in boxes[args.fold])
    elif args.region:
        y0, y1, x0, x1 = args.region
    else:
        y0, y1, x0, x1 = 0, ny, 0, nx

    if not (0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
        raise ValueError(f"Region {(y0, y1, x0, x1)} is outside source grid {(ny, nx)}.")
    if (y1 - y0, x1 - x0) != target_shape:
        raise ValueError(
            f"Selected ROMS crop is {(y1-y0, x1-x0)}, but test output is {target_shape}. "
            "Check --region or --regions-file/--fold."
        )
    return y0, y1, x0, x1


def load_time_indices(spec: str | None, nframes: int, start: int) -> np.ndarray:
    if spec is None:
        return start + np.arange(nframes, dtype=np.int64)
    path = Path(spec)
    if path.is_file():
        values = np.loadtxt(path, dtype=np.int64, delimiter=",")
    else:
        values = np.asarray([int(v.strip()) for v in spec.split(",") if v.strip()], dtype=np.int64)
    values = np.asarray(values).reshape(-1)
    if len(values) != nframes:
        raise ValueError(f"--roms-indices has {len(values)} entries but test file has {nframes} samples.")
    return values


def read_frame(var, index: int) -> np.ndarray:
    """Read a single [y, x] record, converting NetCDF masks to NaN."""
    a = np.ma.asarray(var[index, ...], dtype=np.float64)
    return np.asarray(np.ma.filled(a, np.nan), dtype=np.float64).squeeze()


def grid_metrics(lon: np.ndarray, lat: np.ndarray) -> dict[str, np.ndarray]:
    """Precompute coordinate derivatives for zeta on a curvilinear grid."""
    earth_radius = 6_371_000.0
    lon_rad = np.unwrap(np.deg2rad(lon), axis=1)
    lat_rad = np.deg2rad(lat)
    mean_lat = np.nanmean(lat_rad)
    x = earth_radius * lon_rad * np.cos(mean_lat)
    y = earth_radius * lat_rad
    x_xi, x_eta = np.gradient(x, axis=(1, 0), edge_order=1)
    y_xi, y_eta = np.gradient(y, axis=(1, 0), edge_order=1)
    jac = x_xi * y_eta - x_eta * y_xi
    return {"x_xi": x_xi, "x_eta": x_eta, "y_xi": y_xi, "y_eta": y_eta, "jac": jac}


def vorticity(u: np.ndarray, v: np.ndarray, metrics: dict, device: str, torch=None) -> np.ndarray:
    """Return zeta=dv/dx-du/dy (s-1), using CPU NumPy or CUDA PyTorch."""
    if device == "cuda":
        ut = torch.as_tensor(u, dtype=torch.float64, device=device)
        vt = torch.as_tensor(v, dtype=torch.float64, device=device)
        u_xi, u_eta = torch.gradient(ut, dim=(1, 0), edge_order=1)
        v_xi, v_eta = torch.gradient(vt, dim=(1, 0), edge_order=1)
        x_xi, x_eta = metrics["x_xi"], metrics["x_eta"]
        y_xi, y_eta = metrics["y_xi"], metrics["y_eta"]
        jac = metrics["jac"]
        with torch.no_grad():
            dv_dx = (v_xi * y_eta - v_eta * y_xi) / jac
            du_dy = (u_eta * x_xi - u_xi * x_eta) / jac
            zeta = dv_dx - du_dy
            valid = torch.isfinite(ut) & torch.isfinite(vt) & torch.isfinite(jac) & (torch.abs(jac) >= 1e-12)
            return torch.where(valid, zeta, torch.nan).cpu().numpy()

    u_xi, u_eta = np.gradient(u, axis=(1, 0), edge_order=1)
    v_xi, v_eta = np.gradient(v, axis=(1, 0), edge_order=1)
    x_xi, x_eta = metrics["x_xi"], metrics["x_eta"]
    y_xi, y_eta = metrics["y_xi"], metrics["y_eta"]
    jac = metrics["jac"]
    with np.errstate(divide="ignore", invalid="ignore"):
        dv_dx = (v_xi * y_eta - v_eta * y_xi) / jac
        du_dy = (u_eta * x_xi - u_xi * x_eta) / jac
    zeta = dv_dx - du_dy
    zeta[~np.isfinite(u) | ~np.isfinite(v) | ~np.isfinite(jac) | (np.abs(jac) < 1e-12)] = np.nan
    return zeta


def main() -> None:
    args = parse_args()
    if args.stride < 1 or args.fps < 1 or args.threads < 1:
        raise ValueError("--stride, --fps, and --threads must be positive integers.")

    torch = None
    device = "cpu"
    if args.device != "cpu":
        try:
            import torch as torch_module
            torch = torch_module
            if torch.cuda.is_available():
                device = "cuda"
            elif args.device == "cuda":
                raise RuntimeError("CUDA was requested, but PyTorch cannot see an available GPU.")
        except ImportError:
            if args.device == "cuda":
                raise RuntimeError("CUDA was requested, but PyTorch is not installed in this Python environment.")
    print(f"Vorticity device: {device}; NetCDF read, plotting, and video encoding use CPU.", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Dataset(args.roms_file) as roms, Dataset(args.stage0_test_file) as stage0, Dataset(args.stage1_test_file) as stage1:
        required_test = (args.pred_u, args.pred_v)
        for label, test in (("stage 0", stage0), ("stage 1", stage1)):
            missing = [name for name in required_test if name not in test.variables]
            if missing:
                raise KeyError(f"Missing {label} variables {missing}. Found: {list(test.variables)}")
        for name in (args.roms_u, args.roms_v, args.lon_var, args.lat_var):
            if name not in roms.variables:
                raise KeyError(f"Missing source variable {name!r}. Found: {list(roms.variables)}")

        stage0_u, stage0_v = stage0.variables[args.pred_u], stage0.variables[args.pred_v]
        stage1_u, stage1_v = stage1.variables[args.pred_u], stage1.variables[args.pred_v]
        nframes = stage0_u.shape[0]
        target_shape = tuple(stage0_u.shape[-2:])
        all_shapes = (tuple(stage0_v.shape[-2:]), tuple(stage1_u.shape[-2:]), tuple(stage1_v.shape[-2:]))
        if any(shape != target_shape for shape in all_shapes) or stage1_u.shape[0] != nframes or stage1_v.shape[0] != nframes:
            raise ValueError("Stage 0 and stage 1 predictions must have matching time and spatial dimensions.")

        lon_all = np.asarray(roms.variables[args.lon_var][:], dtype=np.float64)
        lat_all = np.asarray(roms.variables[args.lat_var][:], dtype=np.float64)
        if lon_all.ndim == lat_all.ndim == 1:
            lon_all, lat_all = np.meshgrid(lon_all, lat_all)
        ny, nx = lon_all.shape
        y0, y1, x0, x1 = get_region(args, ny, nx, target_shape)
        lon, lat = lon_all[y0:y1, x0:x1], lat_all[y0:y1, x0:x1]
        def mapped_indices(test, label: str) -> np.ndarray:
            if args.roms_indices is not None:
                return load_time_indices(args.roms_indices, nframes, args.roms_start)
            if "roms_time_index" in test.variables:
                values = np.asarray(test.variables["roms_time_index"][:], dtype=np.int64).reshape(-1)
                if len(values) != nframes:
                    raise ValueError(f"{label} roms_time_index length does not match its time dimension.")
                return values
            return load_time_indices(None, nframes, args.roms_start)

        roms_indices = mapped_indices(stage0, "stage 0")
        stage1_indices = mapped_indices(stage1, "stage 1")
        if not np.array_equal(roms_indices, stage1_indices):
            raise ValueError("Stage 0 and stage 1 files map to different ROMS records; cannot compare frame-by-frame.")
        roms_u_var, roms_v_var = roms.variables[args.roms_u], roms.variables[args.roms_v]
        if np.any(roms_indices < 0) or np.any(roms_indices >= roms_u_var.shape[0]) or np.any(roms_indices >= roms_v_var.shape[0]):
            raise IndexError("One or more mapped ROMS time indices are outside the source time dimension.")
        metrics_np = grid_metrics(lon, lat)
        if device == "cuda":
            metrics = {key: torch.as_tensor(value, dtype=torch.float64, device="cuda") for key, value in metrics_np.items()}
        else:
            metrics = metrics_np

        frame_ids = np.arange(0, nframes, args.stride, dtype=int)

        def fields(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            raw_u = read_frame(roms_u_var, int(roms_indices[i]))[y0:y1, x0:x1]
            raw_v = read_frame(roms_v_var, int(roms_indices[i]))[y0:y1, x0:x1]
            stage0_pred = vorticity(read_frame(stage0_u, i), read_frame(stage0_v, i), metrics, device, torch)
            stage1_pred = vorticity(read_frame(stage1_u, i), read_frame(stage1_v, i), metrics, device, torch)
            raw_vort = vorticity(raw_u, raw_v, metrics, device, torch)
            return raw_vort, stage0_pred, stage1_pred

        if args.vmax is not None:
            vmax = abs(args.vmax)
        else:
            calibration_ids = np.unique(np.linspace(0, nframes - 1, min(nframes, 32), dtype=int))
            samples = []
            for i in calibration_ids:
                for field in fields(int(i)):
                    finite = np.abs(field[np.isfinite(field)])
                    if finite.size:
                        samples.append(finite[::max(1, finite.size // 100_000)])
            if not samples:
                raise ValueError("No finite vorticity values found in the selected region.")
            vmax = float(np.nanpercentile(np.concatenate(samples), 99.5))
            if not np.isfinite(vmax) or vmax <= 0:
                raise ValueError("Could not estimate a positive vorticity color limit; pass --vmax explicitly.")

        fig, axes = plt.subplots(2, 2, figsize=(8, 8), constrained_layout=True, sharex=True, sharey=True)
        titles = ("Raw ROMS", "Stage 0 inference", "Raw ROMS", "Stage 1 inference")
        first_fields = fields(int(frame_ids[0]))
        meshes = []
        initial_fields = (first_fields[0], first_fields[1], first_fields[0], first_fields[2])
        for ax, title, zeta in zip(axes.flat, titles, initial_fields):
            mesh = ax.pcolormesh(lon, lat, zeta, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
            ax.set_title(title)
            ax.set_xlabel("Longitude (°)")
            ax.set_aspect("equal", adjustable="box")
            meshes.append(mesh)
        axes[0, 0].set_ylabel("Latitude (°)")
        axes[1, 0].set_ylabel("Latitude (°)")
        colorbar = fig.colorbar(meshes[-1], ax=axes, orientation="vertical", shrink=0.9, pad=0.02)
        colorbar.set_label("Relative vorticity (s$^{-1}$)")
        title = fig.suptitle("")
        writer = FFMpegWriter(fps=args.fps, codec="libx264",
                              extra_args=["-preset", "ultrafast", "-crf", "23", "-threads", str(args.threads), "-pix_fmt", "yuv420p"],
                              metadata={"title": "Relative vorticity: ROMS, GOFLOW stage 0 and stage 1"})
        print(f"Writing {len(frame_ids)} frames to {out_path}; shared color range ±{vmax:.3e} s^-1", flush=True)
        with writer.saving(fig, str(out_path), dpi=args.dpi):
            for frame_number, i in enumerate(frame_ids):
                zetas = first_fields if frame_number == 0 else fields(int(i))
                panel_fields = (zetas[0], zetas[1], zetas[0], zetas[2])
                for mesh, zeta in zip(meshes, panel_fields):
                    mesh.set_array(np.ma.masked_invalid(zeta).ravel())
                title.set_text(f"Sample {i + 1} of {nframes}  |  ROMS record {roms_indices[i]}")
                writer.grab_frame()
                if frame_number % 100 == 0 or frame_number == len(frame_ids) - 1:
                    print(f"Rendered {frame_number + 1}/{len(frame_ids)}", flush=True)
        plt.close(fig)
    print(f"Done: {out_path}")


if __name__ == "__main__":
    main()
