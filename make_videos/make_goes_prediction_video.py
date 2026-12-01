#!/usr/bin/env python3
"""Four-panel GOES movie: C14 BT/velocity, log gradient, vorticity/f, divergence/f.

Requires numpy, scipy, matplotlib, netCDF4 and an ffmpeg executable.
Reads one frame at a time; never loads the full time series.
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, writers
from matplotlib.colors import Normalize
import numpy as np
from netCDF4 import Dataset, num2date, date2num
from scipy.ndimage import distance_transform_edt


def select_encoder(mode):
    """Test actual NVENC availability, including driver/GPU access, before rendering."""
    if mode == 'cpu':
        return 'libx264', ['-preset', 'medium']
    command = [FFMpegWriter.bin_path(), '-hide_banner', '-loglevel', 'error',
               '-f', 'lavfi', '-i', 'color=c=black:s=64x64:r=1',
               '-frames:v', '1', '-c:v', 'h264_nvenc', '-pix_fmt', 'yuv420p',
               '-f', 'null', '-']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print('Video encoding: NVIDIA NVENC (GPU)', flush=True)
            return 'h264_nvenc', []
        reason = result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        reason = str(exc)
    if mode == 'gpu':
        raise RuntimeError(f'GPU encoding unavailable: {reason}\nUse --encoder auto for CPU fallback.')
    print(f'NVENC unavailable; using CPU encoding. {reason}', flush=True)
    return 'libx264', ['-preset', 'medium']


def read(ds, name, i):
    return np.ma.asarray(ds[name][i], dtype=float).filled(np.nan)


def times(ds):
    v = ds['time']
    dates = num2date(v[:], v.units, calendar=getattr(v, 'calendar', 'standard'))
    seconds = np.asarray(date2num(dates, 'seconds since 1970-01-01', calendar='standard'))
    return dates, seconds


def metrics(lat, lon):
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    pi, pj = np.gradient(phi)
    li, lj = np.gradient(lam)
    xi, xj = 6371000 * np.cos(phi) * li, 6371000 * np.cos(phi) * lj
    yi, yj = 6371000 * pi, 6371000 * pj
    det = xi * yj - xj * yi
    det[np.abs(det) < 1] = np.nan
    return xi, xj, yi, yj, det


def derivative(a, metric):
    ai, aj = np.gradient(a)
    xi, xj, yi, yj, det = metric
    with np.errstate(invalid='ignore', divide='ignore'):
        return (ai * yj - aj * yi) / det, (xi * aj - xj * ai) / det


def limits(samples, symmetric=False):
    pieces = [a[np.isfinite(a)][::max(1, a.size // 100000)] for a in samples]
    values = np.concatenate(pieces)
    if not values.size:
        return (-1, 1)
    lo, hi = np.percentile(values, [2, 98])
    if symmetric:
        bound = max(abs(lo), abs(hi), 1e-8)
        return -bound, bound
    return (lo, hi) if hi > lo else (lo - .5, hi + .5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='GOES prediction NetCDF')
    p.add_argument('--source', '--sst-file', dest='source', type=Path, required=True,
                   help='Prepared GOES input containing BT and log_gradT')
    p.add_argument('-o', '--output', type=Path)
    p.add_argument('--fps', type=int, default=4)
    p.add_argument('--encoder', choices=('auto', 'gpu', 'cpu'), default='auto',
                   help='auto tests NVIDIA NVENC and falls back to CPU; plotting remains on CPU')
    p.add_argument('--dpi', type=int, default=140)
    p.add_argument('--frame-step', type=int, default=1)
    p.add_argument('--plot-stride', type=int, default=4, help='Display every Nth pixel; derivatives use full grid')
    p.add_argument('--quiver-stride', type=int, default=48, help='Arrow spacing in original pixels')
    p.add_argument('--max-frames', type=int, default=None)
    p.add_argument('--cmap', default='RdYlBu_r')
    p.add_argument('--f-floor', type=float, default=1e-6, help='Coriolis floor, matching original movie')
    args = p.parse_args()
    if min(args.fps, args.dpi, args.frame_step, args.plot_stride, args.quiver_stride) < 1:
        p.error('Frame rates, strides and dpi must be positive')
    if args.f_floor <= 0 or (args.max_frames is not None and args.max_frames < 1):
        p.error('f-floor and max-frames must be positive')
    if not writers.is_available('ffmpeg'):
        p.error('ffmpeg is unavailable; load an ffmpeg module or add it to PATH')
    codec, encoder_options = select_encoder(args.encoder)
    output = args.output or args.input.with_suffix('.mp4')
    if output.resolve() in (args.input.resolve(), args.source.resolve()):
        p.error('Output must differ from input files')
    output.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(args.input) as pred, Dataset(args.source) as src:
        dates, pt = times(pred)
        _, st = times(src)
        n = min(len(pt), int(getattr(pred, 'completed_predictions', len(pt))))
        indices = list(range(0, n, args.frame_step))
        if args.max_frames:
            indices = indices[:args.max_frames]
        if not indices:
            p.error('No completed prediction frames')
        lookup = {round(float(t), 3): i for i, t in enumerate(st)}
        if len(lookup) != len(st):
            p.error('Duplicate source timestamps')
        try:
            matching = {i: lookup[round(float(pt[i]), 3)] for i in indices}
        except KeyError:
            p.error('A prediction timestamp has no exact matching source frame')
        lat = np.ma.asarray(src['latitude'][:], dtype=float).filled(np.nan)
        lon = np.ma.asarray(src['longitude'][:], dtype=float).filled(np.nan)
        lon = (lon + 180) % 360 - 180
        shape = lat.shape
        if lat.ndim != 2 or lon.shape != shape:
            p.error('Expected matching 2-D latitude/longitude grids')
        for ds, names in ((src, ('BT', 'log_gradT')), (pred, ('U', 'V', 'mask'))):
            for name in names:
                if ds[name].shape[1:] != shape:
                    p.error(f'{name} does not match the source grid')
        for name, values in (('latitude', lat), ('longitude', lon)):
            if name in pred.variables:
                a = np.ma.asarray(pred[name][:], dtype=float).filled(np.nan)
                if name == 'longitude':
                    a = (a + 180) % 360 - 180
                if not np.allclose(a, values, atol=1e-5, equal_nan=True):
                    p.error('Prediction and source coordinates differ')
        metric = metrics(lat, lon)
        f = 2 * 7.2921159e-5 * np.sin(np.deg2rad(lat))
        f = np.where(np.abs(f) < args.f_floor, np.where(lat < 0, -args.f_floor, args.f_floor), f)
        sl = (slice(None, None, args.plot_stride),) * 2
        qs = (slice(None, None, args.quiver_stride),) * 2
        bad = ~np.isfinite(lat) | ~np.isfinite(lon)
        if bad.all():
            p.error('No valid geographic coordinates')
        # Matplotlib needs finite mesh coordinates, even where data are masked.
        nearest = distance_transform_edt(bad, return_distances=False, return_indices=True)
        plot_lat, plot_lon = lat[tuple(nearest)][sl], lon[tuple(nearest)][sl]

        def frame(i):
            clear = (read(pred, 'mask', i) == 1) & ~bad
            u, v = read(pred, 'U', i), read(pred, 'V', i)
            u[~clear] = np.nan
            v[~clear] = np.nan
            ux, uy = derivative(u, metric)
            vx, vy = derivative(v, metric)
            # Derive from masked velocities so cloud edges cannot create zero-fill gradients.
            fields = [read(src, 'BT', matching[i]), read(src, 'log_gradT', matching[i]),
                      (vx - uy) / f, (ux + vy) / f]
            fields = [np.where(clear, a, np.nan)[sl] for a in fields]
            return fields, u[qs], v[qs]

        print('Sampling fixed color and arrow scales...', flush=True)
        samples = [[], [], [], []]
        speeds = []
        for k in np.unique(np.linspace(0, len(indices)-1, min(12, len(indices)), dtype=int)):
            fields, u, v = frame(indices[k])
            for bucket, a in zip(samples, fields):
                bucket.append(a)
            speeds.append(np.hypot(u, v))
        norms = [Normalize(*limits(s, symmetric=j >= 2)) for j, s in enumerate(samples)]
        finite_speed = np.concatenate([s[np.isfinite(s)] for s in speeds])
        qscale = max(float(np.percentile(finite_speed, 95)) / .22, 1e-6) if finite_speed.size else 1
        fig, axes = plt.subplots(2, 2, figsize=(16, 7), constrained_layout=True)
        titles = ['(a) C14 brightness temperature and predicted velocity',
                  '(b) Log temperature-gradient magnitude', '(c) Relative vorticity ζ/f',
                  '(d) Relative divergence δ/f']
        labels = ['C14 brightness temperature (K)', 'log₁₀ |∇BT| (K/m)', 'ζ/f', 'δ/f']
        cmaps = [args.cmap, 'turbo', 'RdBu_r', 'RdBu_r']
        fields, u, v = frame(indices[0])
        meshes = []
        for ax, title, label, cmap, norm, a in zip(axes.flat, titles, labels, cmaps, norms, fields):
            mesh = ax.pcolormesh(plot_lon, plot_lat, np.ma.masked_invalid(a), shading='nearest', cmap=cmap, norm=norm)
            meshes.append(mesh)
            cb = fig.colorbar(mesh, ax=ax, pad=.012, fraction=.035, shrink=.78, aspect=40)
            cb.set_label(label, fontsize=9)
            cb.ax.tick_params(labelsize=8)
            ax.set(title=title, xlabel='Longitude (°)', ylabel='Latitude (°)')
            ax.set_xlim(np.nanmin(lon), np.nanmax(lon))
            ax.set_ylim(np.nanmin(lat), np.nanmax(lat))
            ax.set_aspect('equal', adjustable='box')
        q = axes[0, 0].quiver(lon[qs], lat[qs], np.ma.masked_invalid(u), np.ma.masked_invalid(v),
                              angles='uv', scale_units='inches', scale=qscale, color='black',
                              edgecolor='white', linewidth=.35, pivot='middle', width=.0025)
        axes[0, 0].quiverkey(q, .82, .06, .25, '0.25 m s$^{-1}$', labelpos='E', coordinates='axes')
        title = fig.suptitle('', fontsize=16)
        fig.supxlabel(f'Near equator: |f| floored at {args.f_floor:g} s⁻¹; white = unavailable/masked', fontsize=8)
        writer = FFMpegWriter(fps=args.fps, codec=codec, bitrate=5000,
                              extra_args=encoder_options + ['-pix_fmt', 'yuv420p'],
                              metadata={'title': 'GOFLOW GOES predictions'})
        print(f'Writing {len(indices)} frames to {output}', flush=True)
        with writer.saving(fig, str(output), dpi=args.dpi):
            for count, i in enumerate(indices, 1):
                fields, u, v = frame(i)
                for mesh, a in zip(meshes, fields):
                    mesh.set_array(np.ma.masked_invalid(a).ravel())
                q.set_UVC(np.ma.masked_invalid(u), np.ma.masked_invalid(v))
                title.set_text(f'GOFLOW GOES-18 predictions — {dates[i].strftime("%Y-%m-%d %H:%M UTC")}')
                writer.grab_frame()
                if count % 10 == 0 or count == len(indices):
                    print(f'  {count}/{len(indices)}', flush=True)
        plt.close(fig)
    print(f'Finished: {output}')


if __name__ == '__main__':
    main()
