"""Horizontal previews, saved P1 diagnostics, and orientation exports.

The dense sampling, LIC and report layout come from the boundary-condition
notebook. Plotting uses the verified run's reference mesh and saved fields.
"""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath
import numpy as np
import pandas as pd


ROTATION = np.array([[0.0, -1.0], [1.0, 0.0]])
GLYPH_COLOR = "#202020"
LOW_ORDER_COLOR = "#B8B8B8"
FIELD_NAMES = {"S": "order", "|u|": "displacement", "Total von Mises stress": "von_mises",
               "u_X": "u_X", "u_Y": "u_Y", "epsilon_XY (P1)": "shear_P1",
               "strain norm (P1)": "strain_norm_P1"}


@dataclass(frozen=True)
class PlotOptions:
    deformation_scale: float = 1.0
    low_s: float = 0.1
    strain_limit: float = 0.10
    gradient_limit: float = 0.20
    director_samples: tuple = (80, 14)
    director_length: float = 0.05
    director_linewidth: float = 0.8
    director_alpha: float = 0.9
    lic_pixels_along: int = 1000
    lic_half_steps: int = 24
    lic_step_pixels: float = 1.0
    lic_seed: int = 2026
    lic_contrast: float = 3.2

    def __post_init__(self):
        if (len(self.director_samples) != 2 or any(type(n) is not int or n < 1 for n in self.director_samples)
                or not np.isfinite(self.director_length) or self.director_length <= 0
                or not np.isfinite(self.director_linewidth) or self.director_linewidth <= 0
                or not 0 <= self.director_alpha <= 1):
            raise ValueError("Invalid dense director sample counts or glyph style")
        positive = (self.low_s, self.strain_limit, self.gradient_limit, self.lic_contrast)
        if (not all(np.isfinite(value) and value > 0 for value in positive)
                or not np.isfinite(self.deformation_scale) or self.deformation_scale < 0
                or type(self.lic_pixels_along) is not int or self.lic_pixels_along < 32
                or type(self.lic_half_steps) is not int or self.lic_half_steps < 1
                or not 0 < self.lic_step_pixels <= 1):
            raise ValueError("Invalid diagnostic thresholds, display scale or LIC settings")


def rotate_points(points, y_max):
    return np.asarray(points) @ ROTATION.T + np.array([y_max, 0.0])


def rotate_vectors(vectors):
    return np.asarray(vectors) @ ROTATION.T


def _barycentric(points, coords, triangles):
    triangulation = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)
    cells = triangulation.get_trifinder()(points[:, 0], points[:, 1])
    inside = cells >= 0
    vertices = triangles[cells[inside]]
    edges = coords[vertices[:, 1:]] - coords[vertices[:, :1]]
    local = np.linalg.solve(edges.transpose(0, 2, 1),
                            (points[inside] - coords[vertices[:, 0]])[..., None])[..., 0]
    weights = np.column_stack((1 - local.sum(axis=1), local))
    if np.any(weights < -1e-8):
        raise ValueError("Interpolation point outside its triangle")
    return inside, vertices, weights


def _material_samples(coords, triangles, reference_xy, y_max, counts):
    nx, ny = counts
    lower, upper = reference_xy.min(axis=0), reference_xy.max(axis=0)
    gx = lower[0] + (np.arange(nx) + 0.5) * (upper[0] - lower[0]) / nx
    gy = lower[1] + (np.arange(ny) + 0.5) * (upper[1] - lower[1]) / ny
    xx, yy = np.meshgrid(gx, gy)
    points = np.column_stack((yy.ravel(), y_max - xx.ravel()))
    inside, vertices, weights = _barycentric(points, coords, triangles)
    return points[inside], vertices, weights


def _dense_segments(samples, frame, options, y_max):
    points, vertices, weights = samples
    qxx = np.sum(weights * frame["Qxx"][vertices], axis=1)
    qxy = np.sum(weights * frame["Qxy"][vertices], axis=1)
    sampled_s = np.sum(weights * frame["S"][vertices], axis=1)
    displacement = np.sum(weights[:, :, None] * frame["u"][vertices], axis=1)
    valid = (sampled_s >= options.low_s) & (np.hypot(qxx, qxy) >= options.low_s)
    theta = 0.5 * np.arctan2(qxy[valid], qxx[valid])
    centers = points[valid] + options.deformation_scale * displacement[valid]
    offset = 0.5 * options.director_length * np.column_stack((np.cos(theta), np.sin(theta)))
    return rotate_points(np.stack((centers - offset, centers + offset), axis=1), y_max)


def _glyphs(ax, segments, xy, triangles, options, *, color=GLYPH_COLOR):
    artist = LineCollection(segments, colors=color, linewidths=options.director_linewidth,
                            alpha=options.director_alpha, zorder=2)
    ax.add_collection(artist)
    artist.set_clip_path(PlotPath.make_compound_path_from_polys(xy[triangles]), ax.transData)
    return artist


def preview_mesh(model, params, initial_q, options, tag_names):
    """Draw the actual undeformed mesh and its tagged walls with the original BC."""
    from solver import wall_displacement

    if params.bc_mode != "original":
        raise ValueError("This geometry preview uses the original whole-wall loading")
    coords, triangles = model["coords"], model["triangles"]
    y_max = coords[:, 1].max()
    xy = rotate_points(coords, y_max)
    initial = dict(u=np.zeros_like(coords), Qxx=np.full(len(coords), initial_q[0]),
                   Qxy=np.full(len(coords), initial_q[1]), S=np.full(len(coords), np.hypot(*initial_q)))
    samples = _material_samples(coords, triangles, xy, y_max, options.director_samples)
    fig, ax = plt.subplots(figsize=(13, 3.6), layout="constrained")
    ax.triplot(xy[:, 0], xy[:, 1], triangles, color="#DAE1E3", linewidth=0.25)
    _glyphs(ax, _dense_segments(samples, initial, options, y_max), xy, triangles, options)
    colors = {"Actuated": "darkorange", "Fixed": "navy", "Traction-free": "gray"}
    for tag, name in tag_names.items():
        edges = model["tagged_edges"][model["tags"] == tag]
        if not len(edges):
            raise ValueError(f"Geometry preview is missing boundary tag {tag}")
        ax.add_collection(LineCollection(xy[edges], colors=colors[name], linewidths=2,
                                         label=f"{name} (tag {tag})", zorder=4))
        if name == "Actuated":
            wall = coords[np.unique(edges)]
            targets = np.linspace(wall[:, 1].min(), wall[:, 1].max(), 12)
            selected = np.unique(np.abs(wall[:, 1, None] - targets).argmin(axis=0))
            origins = rotate_points(wall[selected], y_max)
            preview_t = min(params.t_end, params.T / 2)
            vectors = rotate_vectors(np.tile([0, wall_displacement(preview_t, params)], (len(origins), 1)))
            if np.any(vectors):
                ax.quiver(*origins.T, *vectors.T, angles="xy", scale_units="xy", scale=1,
                          color=colors[name], zorder=5, label=f"Imposed displacement at t = {preview_t:g}")
                ax.update_datalim(origins + vectors)
    g = model["geometry"]
    ax.set(aspect="equal", xlabel="X = y_max − y", ylabel="Y = x",
           title=f"{g['version']}  |  Initial directors and boundary conditions")
    ax.autoscale_view()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=4, frameon=False)
    return fig


def reconstructed_fields(coords, triangles, frame):
    """Gradients of the saved P1 displacement in reference coordinates."""
    edges = coords[triangles[:, 1:]] - coords[triangles[:, :1]]
    u = frame["u"]
    du = u[triangles[:, 1:]] - u[triangles[:, :1]]
    gradient = np.linalg.solve(edges, du).transpose(0, 2, 1)
    strain = 0.5 * (gradient + gradient.transpose(0, 2, 1))
    return gradient, strain, np.linalg.det(np.eye(2) + gradient)


def _lic_bilinear(array, x, y):
    height, width = array.shape[:2]
    good = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width - 1) & (y >= 0) & (y < height - 1)
    sx, sy = np.clip(x, 0, width - 1.000001), np.clip(y, 0, height - 1.000001)
    ix, iy = sx.astype(int), sy.astype(int)
    fx, fy = sx - ix, sy - iy
    if array.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    value = ((1-fx)*(1-fy)*array[iy, ix] + fx*(1-fy)*array[iy, ix+1]
             + (1-fx)*fy*array[iy+1, ix] + fx*fy*array[iy+1, ix+1])
    return value, good


def _lic_convolve(q, order, noise, material_mask, options):
    """Midpoint traces, sign-continuous nematic tangents and Hann convolution."""
    valid = material_mask & (order >= options.low_s) & (np.linalg.norm(q, axis=2) >= options.low_s)
    support_grid = valid.astype(float)
    rows, cols = np.nonzero(valid)
    seeds = np.column_stack((cols, rows)).astype(float)

    def tangent(points, previous):
        values, inside = _lic_bilinear(q, points[:, 0], points[:, 1])
        support, _ = _lic_bilinear(support_grid, points[:, 0], points[:, 1])
        # All interpolation support must be valid to trace across a pixel.
        ok = inside & (support > 1 - 1e-10) & (np.linalg.norm(values, axis=1) >= options.low_s)
        angle = 0.5 * np.arctan2(values[:, 1], values[:, 0])
        direction = np.column_stack((np.cos(angle), np.sin(angle)))
        if previous is not None:
            direction *= np.where(np.sum(direction * previous, axis=1) < 0, -1.0, 1.0)[:, None]
        return direction, ok

    initial, _ = tangent(seeds, None)
    total, weight = noise[rows, cols].copy(), np.ones(len(rows))
    for sign in (-1.0, 1.0):
        points, previous, live = seeds.copy(), sign * initial, np.ones(len(rows), dtype=bool)
        for step in range(1, options.lic_half_steps + 1):
            first, ok1 = tangent(points, previous)
            middle, ok2 = tangent(points + 0.5 * options.lic_step_pixels * first, first)
            following = points + options.lic_step_pixels * middle
            _, ok3 = tangent(following, middle)
            values, inside = _lic_bilinear(noise, following[:, 0], following[:, 1])
            live &= ok1 & ok2 & ok3 & inside
            kernel = 0.5 * (1 + np.cos(np.pi * step / (options.lic_half_steps + 1)))
            total[live] += kernel * values[live]
            weight[live] += kernel
            points, previous = following, middle
    result = np.zeros(valid.shape)
    result[rows, cols] = np.clip(0.5 + options.lic_contrast * (total / weight - 0.5), 0, 1)
    return np.ma.array(result, mask=~valid)


class Postprocessor:
    """Share axes, diagnostics and sampling grids across one verified run."""

    def __init__(self, run, options):
        self.run = run
        self.options = options
        self.coords, self.triangles = run["coords"], run["triangles"]
        self.boundary, self.frames, self.times = run["boundary"], run["frames"], run["times"]
        self.y_max = self.coords[:, 1].max()
        self.reference_xy = rotate_points(self.coords, self.y_max)

    def positions(self, frame):
        return rotate_points(self.coords + self.options.deformation_scale * frame["u"], self.y_max)

    @cached_property
    def diagnostics(self):
        coords, tri, options = self.coords, self.triangles, self.options
        areas = 0.5 * np.abs(np.linalg.det(coords[tri[:, 1:]] - coords[tri[:, :1]]))
        weights = np.zeros(len(coords))
        np.add.at(weights, tri.ravel(), np.repeat(areas / 3, 3))
        weights /= weights.sum()
        initial = self.frames[0]
        theta0 = 0.5 * np.arctan2(initial["Qxy"], initial["Qxx"])
        records = []
        for frame in self.frames:
            gradient, strain, det = reconstructed_fields(coords, tri, frame)
            strain_norm = np.linalg.norm(strain, axis=(1, 2))
            theta = 0.5 * np.arctan2(frame["Qxy"], frame["Qxx"])
            delta = np.abs(0.5 * np.arctan2(np.sin(2 * (theta-theta0)), np.cos(2 * (theta-theta0))))
            valid = (frame["S"] >= options.low_s) & (initial["S"] >= options.low_s)
            qualified = weights[valid].sum()
            records.append(dict(
                t=frame["t"], max_u=np.linalg.norm(frame["u"], axis=1).max(),
                max_grad=np.linalg.norm(gradient, axis=(1, 2)).max(), max_strain=strain_norm.max(),
                min_detF=det.min(), strain_area_fraction=areas @ (strain_norm > options.strain_limit) / areas.sum(),
                inverted_area_fraction=areas @ (det <= 0) / areas.sum(),
                display_min_detF=np.linalg.det(np.eye(2) + options.deformation_scale * gradient).min(),
                min_S=frame["S"].min(), max_S=frame["S"].max(),
                mean_abs_dtheta=weights @ delta, max_abs_dtheta=delta.max(),
                masked_mean_abs_dtheta=(weights[valid] @ delta[valid]) / qualified if qualified else np.nan,
                low_order_area_fraction=weights[~valid].sum(),
                max_Q_error=max(np.abs(frame[key] - initial[key]).max() for key in ("Qxx", "Qxy")),
                max_S_error=np.abs(frame["S"] - initial["S"]).max(),
            ))
        return pd.DataFrame(records).set_index("t", drop=False)

    @cached_property
    def preferred_boundary_angle(self):
        preferred = self.run["anchoring"].get("preferred_q")
        if preferred is None or np.hypot(*preferred) == 0:
            return None
        return 0.5 * np.arctan2(preferred[1], preferred[0])

    @cached_property
    def boundary_diagnostics(self):
        """Integrate the saved P1 Q trace on each reference wall."""
        points, weights = np.polynomial.legendre.leggauss(8)
        fraction = (1 + points) / 2
        basis = np.column_stack((1 - fraction, fraction))
        preferred = self.preferred_boundary_angle
        records = []
        for wall, edges in self.run["wall_facets"].items():
            if not len(edges):
                continue
            edge_lengths = np.linalg.norm(self.coords[edges[:, 1]] - self.coords[edges[:, 0]], axis=1)
            measure = edge_lengths[:, None] * weights / 2
            length = edge_lengths.sum()
            for frame in self.frames:
                qxx = frame["Qxx"][edges] @ basis.T
                qxy = frame["Qxy"][edges] @ basis.T
                order = np.hypot(qxx, qxy)
                valid = order >= self.options.low_s
                valid_length = measure[valid].sum()
                pennation = deviation = np.nan
                if valid_length > 0:
                    theta = 0.5 * np.arctan2(qxy[valid], qxx[valid])
                    pennation = np.degrees(measure[valid] @ (np.pi / 2 - np.abs(theta)) / valid_length)
                    if preferred is not None:
                        phase = 2 * (theta - preferred)
                        delta = 0.5 * np.abs(np.arctan2(np.sin(phase), np.cos(phase)))
                        deviation = np.degrees(measure[valid] @ delta / valid_length)
                records.append(dict(t=frame["t"], wall=wall, reference_length=length,
                                    mean_pennation_deg=pennation, mean_abs_deviation_deg=deviation,
                                    mean_S=np.sum(measure * order) / length,
                                    low_order_fraction=measure[~valid].sum() / length))
        return pd.DataFrame.from_records(records)

    def deformation_warning(self, frame):
        row = self.diagnostics.loc[frame["t"]]
        if min(row.min_detF, row.display_min_detF) <= 0:
            return "NONPHYSICAL PREVIEW: local P1 inversion"
        if row.max_strain > self.options.strain_limit or row.max_grad > self.options.gradient_limit:
            return "Local P1 large-strain/gradient flag"
        return "No local P1 deformation-screen flag"

    @cached_property
    def position_bounds(self):
        low, high = self.reference_xy.min(axis=0), self.reference_xy.max(axis=0)
        for frame in self.frames:
            xy = self.positions(frame)
            low, high = np.minimum(low, xy.min(axis=0)), np.maximum(high, xy.max(axis=0))
        return low, high

    @cached_property
    def material_samples(self):
        return _material_samples(self.coords, self.triangles, self.reference_xy,
                                 self.y_max, self.options.director_samples)

    @cached_property
    def raster(self):
        low, high = self.position_bounds
        padding = 0.05 * np.maximum(high - low, 0.1)
        low, high = low - padding, high + padding
        nx = self.options.lic_pixels_along
        pixel = (high[0] - low[0]) / nx
        ny = max(2, int(np.ceil((high[1] - low[1]) / pixel)))
        xx, yy = np.meshgrid(low[0] + (np.arange(nx) + 0.5) * pixel,
                             low[1] + (np.arange(ny) + 0.5) * pixel)
        return (np.column_stack((xx.ravel(), yy.ravel())), xx.shape, pixel,
                (low[0], high[0], low[1], low[1] + ny * pixel))

    @cached_property
    def material_noise(self):
        return np.random.default_rng(self.options.lic_seed).random(self.raster[1])

    def orientation_texture(self, frame, *, mask_only=False):
        points, shape, pixel, extent = self.raster
        inside, vertices, weights = _barycentric(points, self.positions(frame), self.triangles)

        def interpolate(values):
            return np.sum(weights * values[vertices], axis=1)

        q = np.zeros((len(points), 2))
        order = np.zeros(len(points))
        # Display rotation R Q R^T for +90 degrees. No deformation rotation of Q.
        q[inside, 0], q[inside, 1] = -interpolate(frame["Qxx"]), -interpolate(frame["Qxy"])
        order[inside] = interpolate(frame["S"])
        if mask_only:
            low_order = inside & ((order < self.options.low_s) | (np.linalg.norm(q, axis=1) < self.options.low_s))
            return np.ma.array(np.ones(shape), mask=~low_order.reshape(shape))

        material_x, material_y = (interpolate(self.reference_xy[:, i]) for i in range(2))
        noise = np.zeros(len(points))
        noise[inside], noise_ok = _lic_bilinear(
            self.material_noise, (material_x - extent[0]) / pixel - 0.5,
            (material_y - extent[2]) / pixel - 0.5,
        )
        if not noise_ok.all():
            raise ValueError("Reference noise grid does not cover material coordinates")
        material = inside.reshape(shape)
        texture = _lic_convolve(q.reshape(*shape, 2), order.reshape(shape), noise.reshape(shape),
                                material, self.options)
        rgb = plt.get_cmap("gray")(texture, bytes=True)[..., :3].copy()
        rgb[~material] = 255
        rgb[material & np.ma.getmaskarray(texture)] = np.rint(255 * np.array(to_rgb(LOW_ORDER_COLOR)))
        return rgb

    def draw_orientation(self, ax, frame, mode, *, presentation=False):
        xy = self.positions(frame)
        row = self.diagnostics.loc[frame["t"]]
        invert = min(row.min_detF, row.display_min_detF) <= 0
        ax.set_facecolor("white")
        extent = self.raster[3]
        if invert:
            ax.text(0.5, 0.5, "Orientation unavailable: local P1 inversion", ha="center",
                    transform=ax.transAxes, bbox=dict(facecolor="white", edgecolor="none"), zorder=6)
        else:
            clip = PlotPath.make_compound_path_from_polys(xy[self.triangles])
            if mode == "LIC":
                image = ax.imshow(self.orientation_texture(frame), origin="lower", extent=extent,
                                  interpolation="nearest", rasterized=True)
            elif mode == "glyphs":
                _glyphs(ax, _dense_segments(self.material_samples, frame, self.options, self.y_max),
                        xy, self.triangles, self.options)
                # Mask interpolated low order without computing LIC or generating noise.
                image = ax.imshow(self.orientation_texture(frame, mask_only=True), origin="lower", extent=extent,
                                  cmap=ListedColormap([LOW_ORDER_COLOR]), vmin=0, vmax=1,
                                  interpolation="nearest", rasterized=True, zorder=3)
            else:
                raise ValueError("Choose glyphs or LIC")
            image.set_clip_path(clip, ax.transData)
        ax.add_collection(LineCollection(xy[self.boundary], colors="black", linewidths=0.8, zorder=4))
        ax.add_collection(LineCollection(self.reference_xy[self.boundary], colors=".55",
                                         linestyles="dashed", linewidths=0.7, zorder=4))
        if presentation:
            low, high = self.position_bounds
            ax.set(xlim=(low[0] - 0.04, high[0] + 0.04), ylim=(low[1] - 0.04, high[1] + 0.04), aspect="equal")
            ax.set_axis_off()
        else:
            method = "Dense directors" if mode == "glyphs" else "LIC"
            ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", xlabel="X", ylabel="Y",
                   title=f"{method} | saved t = {frame['t']:g}\n{self.deformation_warning(frame)}")

    def selected_frames(self, targets):
        selected = {}
        for target in targets:
            if not np.isfinite(target) or target < self.times[0] or target > self.times[-1] + 1e-8:
                raise ValueError(f"Requested time {target} is outside the saved interval")
            index = np.argmin(np.abs(self.times - target))
            actual = self.times[index]
            if not np.isclose(target, actual, atol=1e-8, rtol=0):
                warnings.warn(f"Requested t = {target:g}; using saved t = {actual:g}", stacklevel=2)
            selected[index] = self.frames[index]
        return [selected[index] for index in sorted(selected)]

    def field(self, frame, name):
        if name in {"S", "Total von Mises stress"}:
            values = frame["S" if name == "S" else "von_mises"]
        elif name == "|u|":
            values = np.linalg.norm(frame["u"], axis=1)
        elif name in {"u_X", "u_Y"}:
            values = rotate_vectors(frame["u"])[:, 0 if name == "u_X" else 1]
        else:
            _, strain, _ = reconstructed_fields(self.coords, self.triangles, frame)
            if name == "epsilon_XY (P1)":
                return (ROTATION @ strain @ ROTATION.T)[:, 0, 1]
            if name == "strain norm (P1)":
                return np.linalg.norm(strain, axis=(1, 2))
            raise ValueError(f"Unknown static field {name}")
        return values[self.triangles].mean(axis=1)

    def draw_field(self, ax, frame, name, norm, *, signed, director_overlay):
        xy = self.positions(frame)
        artist = PolyCollection(xy[self.triangles], array=self.field(frame, name), norm=norm,
                                cmap="RdBu_r" if signed else "viridis", edgecolors="none")
        ax.add_collection(artist)
        ax.add_collection(LineCollection(xy[self.boundary], colors="black", linewidths=0.8))
        ax.add_collection(LineCollection(self.reference_xy[self.boundary], colors="gray",
                                         linestyles="dashed", linewidths=0.8))
        if name == "S" and director_overlay:
            _glyphs(ax, _dense_segments(self.material_samples, frame, self.options, self.y_max),
                    xy, self.triangles, self.options, color="crimson")
        extent = self.raster[3]
        ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", xlabel="X", ylabel="Y",
               title=f"{name} | saved t = {frame['t']:g}")
        ax.text(0.01, 0.02, self.deformation_warning(frame), transform=ax.transAxes, fontsize=8,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        return artist


def _validate_modes(modes):
    if not modes or not set(modes) <= {"LIC", "glyphs"} or len(set(modes)) != len(modes):
        raise ValueError("Choose LIC, glyphs, or both once each")


def _finish_figure(fig, path, *, show, dpi):
    try:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                staged = Path(temp) / path.name
                fig.savefig(staged, dpi=dpi)
                staged.replace(path)
        if show:
            plt.show()
    finally:
        plt.close(fig)


def _save_diagnostic_table(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        data.to_csv(staged, index=False)
        staged.replace(path)
    return path


def save_diagnostics(post):
    path = post.run["output"] / "diagnostics" / "saved_P1_diagnostics.csv"
    return _save_diagnostic_table(post.diagnostics, path)


def boundary_diagnostic_outputs(post, *, save, show, dpi):
    data = post.boundary_diagnostics
    if data.empty or not (save or show):
        return []
    directory = post.run["output"] / "diagnostics"
    paths = []
    if save:
        paths.append(_save_diagnostic_table(data, directory / "wall_orientation.csv"))
    fig, (pennation, order, deviation) = plt.subplots(3, 1, sharex=True, figsize=(7, 7), layout="constrained")
    for wall, values in data.groupby("wall", sort=False):
        pennation.plot(values.t, values.mean_pennation_deg, label=wall.capitalize())
        order.plot(values.t, values.mean_S, label=wall.capitalize())
        deviation.plot(values.t, values.mean_abs_deviation_deg, label=wall.capitalize())
    preferred = post.preferred_boundary_angle
    if preferred is not None:
        angle = 90 - abs(np.degrees(preferred))
        label = "Preferred" if post.run["anchoring"].get("boundary_tags") else "Reference"
        pennation.axhline(angle, color=".4", linestyle="--", label=f"{label}, {angle:g}°")
    pennation.set(ylabel="Mean pennation (°)", title=f"Angles use S ≥ {post.options.low_s:g}. Gaps indicate no valid samples.")
    order.set(ylabel="Mean nematic order S")
    deviation.set(xlabel="Time", ylabel="Mean absolute deviation (°)")
    if preferred is None:
        deviation.text(0.5, 0.5, "Preferred axis unavailable", transform=deviation.transAxes,
                       ha="center", va="center")
    pennation.legend()
    order.legend()
    path = directory / "wall_orientation.pdf" if save else None
    _finish_figure(fig, path, show=show, dpi=dpi)
    if path:
        paths.append(path)
    return paths


def _sweep_history(post):
    bulk = post.diagnostics
    history = pd.DataFrame(dict(
        t=bulk.t,
        bulk_mean_abs_rotation_deg=np.degrees(bulk.masked_mean_abs_dtheta),
        bulk_min_S=bulk.min_S,
        bulk_max_S=bulk.max_S,
        low_order_area_pct=100 * bulk.low_order_area_fraction,
        min_detF=bulk.min_detF,
        max_strain=bulk.max_strain,
        inverted_area_pct=100 * bulk.inverted_area_fraction,
    ))
    walls = post.boundary_diagnostics
    if walls.empty or set(walls.wall) != {"actuated", "fixed"}:
        raise ValueError(f"Both wall traces are required for comparison at {post.run['raw']}")
    for wall, readings in walls.groupby("wall"):
        values = readings.set_index("t")
        for column in ("mean_abs_deviation_deg", "mean_pennation_deg", "mean_S"):
            history[f"{wall}_{column}"] = values[column].reindex(history.index)
    return history


def _sweep_figures(histories, summary, panels, shape, colors, directory, name, *, save, show, dpi):
    rows, cols = shape
    size = (3.4 * cols + 0.8, 2.45 * rows + 1.0)
    time_fig, time_axes = plt.subplots(rows, cols, figsize=size, squeeze=False, sharex=True)
    time_fig.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.80, wspace=0.47, hspace=0.64)
    beta_fig, beta_axes = plt.subplots(rows, cols, figsize=size, squeeze=False, sharex=True)
    beta_fig.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.80, wspace=0.47, hspace=0.64)
    positive = summary.loc[summary.beta.gt(0)].sort_values("beta")
    references = summary.loc[summary.anchoring_mode.isin(["free", "hard"])]
    reference_styles = {"free": ":", "hard": "--"}
    try:
        for index, (time_ax, beta_ax) in enumerate(zip(time_axes.flat, beta_axes.flat)):
            if index >= len(panels):
                time_ax.set_visible(False)
                beta_ax.set_visible(False)
                continue
            key, ylabel, title = panels[index]
            for case, values in histories.items():
                time_ax.plot(values.t, values[key], color=colors[case], linewidth=1.5)
            beta_ax.set_xscale("log")
            if not positive.empty:
                beta_ax.plot(positive.beta, positive[key], color=".6", linewidth=1.15)
                beta_ax.scatter(positive.beta, positive[key], c=[colors[case] for case in positive.case],
                                s=24, zorder=3)
            for row in references.itertuples(index=False):
                value = getattr(row, key)
                if np.isfinite(value):
                    beta_ax.axhline(value, color=colors[row.case], linestyle=reference_styles[row.anchoring_mode])
            for ax in (time_ax, beta_ax):
                ax.set(ylabel=ylabel, title=title)
                ax.grid(alpha=0.22)
                if index + cols >= len(panels):
                    ax.tick_params(labelbottom=True)
            if index + cols >= len(panels):
                time_ax.set_xlabel("Time")
                beta_ax.set_xlabel("β = WL/K (log scale)")
            if positive.empty:
                beta_ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        paired = [(0, 1), (2, 3), (4, 5)] if name == "walls" else [(1, 2)]
        for left, right in paired:
            low, high = zip(time_axes.flat[left].get_ylim(), time_axes.flat[right].get_ylim())
            for index in (left, right):
                time_axes.flat[index].set_ylim(min(low), max(high))
        for time_ax, beta_ax in zip(time_axes.flat, beta_axes.flat):
            if time_ax.get_visible():
                beta_ax.set_ylim(time_ax.get_ylim())
        figure_title = "Wall orientation" if name == "walls" else "Bulk order and mechanical diagnostics"
        time_fig.suptitle(f"{figure_title} over time", y=0.99)
        beta_fig.suptitle(f"{figure_title} at final saved time", y=0.99)
        labels = ["Free (β = 0)" if row.anchoring_mode == "free" else
                  "Hard (Dirichlet)" if row.anchoring_mode == "hard" else f"β = {row.beta:g}"
                  for row in summary.itertuples(index=False)]
        for fig, final in ((time_fig, False), (beta_fig, True)):
            handles = [Line2D([], [], color=colors[row.case],
                              linestyle=reference_styles.get(row.anchoring_mode, "None") if final else "-",
                              marker="o" if final and row.beta > 0 else None)
                       for row in summary.itertuples(index=False)]
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93),
                       ncol=min(5, len(labels)), frameon=False)
        if positive.empty:
            beta_fig.text(0.5, 0.015, "No completed cases with finite positive β.", ha="center")
        paths = []
        for fig, suffix in ((time_fig, "history"), (beta_fig, "final_vs_beta")):
            path = directory / f"{name}_{suffix}.pdf" if save else None
            _finish_figure(fig, path, show=show, dpi=dpi)
            if path is not None:
                paths.append(path)
        return paths
    finally:
        plt.close(time_fig)
        plt.close(beta_fig)


def anchoring_sweep_diagnostics(raw_paths, case_order, output_root, sweep_dir, options, *,
                                save, show, save_reports, dpi):
    """Regenerate the comparison using completed, verified snapshots."""
    from geometry_workflow import open_saved_run

    if not raw_paths or not (save or show or save_reports):
        return pd.DataFrame(), []
    histories, records, paths = {}, [], []
    for case, raw in raw_paths.items():
        post = Postprocessor(open_saved_run(raw, output_root), options)
        history = _sweep_history(post)
        histories[case] = history
        meta, anchor = post.run["metadata"], post.run["anchoring"]
        mode = anchor["type"]
        beta = 0.0 if mode == "free" else anchor.get("beta")
        extrapolation = np.inf if mode == "free" else anchor.get("extrapolation_length")
        qxx, qxy = anchor["preferred_q"]
        records.append(dict(case=case, anchoring_mode=mode, beta=beta, W_anch=anchor["strength"],
                            K=meta["K"], L=meta["L"], K_over_W=extrapolation,
                            preferred_Qxx=qxx, preferred_Qxy=qxy, low_s_threshold=options.low_s,
                            raw_path=str(raw), **history.iloc[-1].to_dict()))
        if save_reports:
            sweep_root = Path(sweep_dir).resolve()
            case_dir = post.run["output"] if post.run["output"].is_relative_to(sweep_root) else sweep_root / case
            path = case_dir / "diagnostics" / "parameters.pdf"
            paths.append(diagnostic_report(post, "glyphs", save=True, show=False, dpi=dpi, output_path=path))
    summary = pd.DataFrame.from_records(records)
    for column in ("beta", "W_anch", "K_over_W"):
        summary[column] = pd.to_numeric(summary[column])
    directory = Path(sweep_dir) / "comparison"
    if save:
        paths.append(_save_diagnostic_table(summary, directory / "anchoring_summary.csv"))
    if not (save or show):
        return summary, paths
    finite_cases = [case for case in case_order if case not in {"beta_0_free", "hard_anchoring"}]
    colors = dict(zip(finite_cases, plt.get_cmap("viridis")(np.linspace(0.15, 0.8, len(finite_cases)))))
    colors.update(beta_0_free="#b85516", hard_anchoring="#262626")
    wall_panels = [(f"{wall}_{key}", ylabel, f"{wall.capitalize()} wall" if row == 0 else "")
                   for row, (key, ylabel) in enumerate((
                       ("mean_abs_deviation_deg", "Mean absolute deviation (°)"),
                       ("mean_pennation_deg", "Mean pennation (°)"), ("mean_S", "Mean nematic order S")))
                   for wall in ("actuated", "fixed")]
    bulk_panels = [(key, ylabel, "") for key, ylabel in (
        ("bulk_mean_abs_rotation_deg", "Mean absolute bulk rotation (°)"),
        ("bulk_min_S", "Minimum bulk S"), ("bulk_max_S", "Maximum bulk S"),
        ("low_order_area_pct", "Low-order area (%)"), ("min_detF", "Minimum det(F)"),
        ("max_strain", "Maximum P1 strain norm"), ("inverted_area_pct", "Inverted area (%)"))]
    for panels, shape, name in ((wall_panels, (3, 2), "walls"), (bulk_panels, (2, 4), "bulk_mechanics")):
        paths.extend(_sweep_figures(histories, summary, panels, shape, colors, directory, name,
                                    save=save, show=show, dpi=dpi))
    return summary, paths


def static_figures(post, times, modes, fields, *, presentation, save, show, dpi):
    """Use common spatial bounds and field scales over the verified saved history."""
    if not (save or show):
        return []
    _validate_modes(modes)
    frames = post.selected_frames(times)
    if not frames:
        raise ValueError("Select at least one static figure time")
    paths = []
    folder = post.run["output"] / "figures"
    style = "presentation" if presentation else "annotated"
    fig, axes = plt.subplots(len(frames), len(modes), figsize=(8 * len(modes), 2.8 * len(frames)),
                             squeeze=False, layout="constrained")
    try:
        for row, frame in enumerate(frames):
            for col, mode in enumerate(modes):
                ax = axes[row, col]
                post.draw_orientation(ax, frame, mode, presentation=presentation)
                if presentation:
                    title = "Dense directors" if mode == "glyphs" else "LIC"
                    ax.set_title(f"{title} | t = {frame['t']:g}")
        fig.suptitle(f"{post.run['label']} | {post.run['geometry']['version']}")
        name = f"orientation_{'_'.join(modes)}_{style}.pdf"
        path = folder / name if save else None
        _finish_figure(fig, path, show=show, dpi=dpi)
        if path:
            paths.append(path)
    finally:
        plt.close(fig)

    for name in fields:
        if name not in FIELD_NAMES:
            raise ValueError(f"Unknown static field {name}")
        signed = name in {"u_X", "u_Y", "epsilon_XY (P1)"}
        limit = 1e-12
        for frame in post.frames:
            values = post.field(frame, name)
            limit = max(limit, np.abs(values).max() if signed else values.max())
        norm = Normalize(-limit if signed else 0, limit)
        fig, axes = plt.subplots(len(frames), 1, figsize=(12, 2.7 * len(frames)),
                                 squeeze=False, layout="constrained")
        try:
            for ax, frame in zip(axes.flat, frames):
                artist = post.draw_field(ax, frame, name, norm, signed=signed, director_overlay="glyphs" in modes)
            fig.colorbar(artist, ax=list(axes.flat), label=name, shrink=0.8)
            fig.suptitle(f"{post.run['label']} | display scale {post.options.deformation_scale:g}")
            path = folder / f"{FIELD_NAMES[name]}_timepoints.pdf" if save else None
            _finish_figure(fig, path, show=show, dpi=dpi)
            if path:
                paths.append(path)
        finally:
            plt.close(fig)
    return paths


def _ffmpeg():
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("MP4 export needs FFmpeg on PATH or the imageio-ffmpeg package") from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def _verify_export(path, count, ffmpeg):
    if path.suffix == ".gif":
        from PIL import Image

        with Image.open(path) as gif:
            if gif.n_frames != count:
                raise RuntimeError(f"GIF has {gif.n_frames} frames; expected {count}")
            for index in range(count):
                gif.seek(index)
                gif.load()
        return
    check = subprocess.run([ffmpeg, "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
                            "-vsync", "0", "-progress", "pipe:1", "-f", "null", "-"],
                           capture_output=True, text=True, check=False)
    counts = [int(line.split("=", 1)[1]) for line in check.stdout.splitlines() if line.startswith("frame=")]
    if check.returncode or check.stderr.strip() or not counts or counts[-1] != count:
        raise RuntimeError(f"MP4 decode/frame-count verification failed: expected {count}; {check.stderr}")


def _animation_figure(post, mode, presentation):
    if presentation:
        # Preserve the full-width specimen and single title line of the reviewed LIC movie.
        low, high = post.position_bounds
        span_x, span_y = high - low + 0.08
        width, title_height = 16.0, 0.40
        height = width * span_y / span_x + title_height
        fig = plt.figure(figsize=(width, height), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1 - title_height / height])
        clock = fig.text(0.5, 1 - 0.5 * title_height / height, "", ha="center", va="center", fontsize=15)
    else:
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.20, top=0.70)
        meta = post.run["metadata"]
        fig.suptitle(f"{post.run['label']} | {post.run['geometry']['version']} | {mode}\n"
                     f"γ = {meta['gamma']:g}, ζeff = {meta['zeta_eff']:g}, {meta['bc_mode']} BC", fontsize=11)
        fig.text(0.5, 0.04, f"Light grey: S or interpolated |Q| < {post.options.low_s:g} | "
                 f"Display scale {post.options.deformation_scale:g}", ha="center", fontsize=8)
        clock = fig.text(0.98, 0.93, "", ha="right", fontsize=8)
    return fig, ax, clock


def export_animations(post, modes, formats, *, presentation, fps, dpi, save, show):
    """Render every saved frame and publish only a completely decoded export."""
    if not (save or show):
        return []
    _validate_modes(modes)
    if not formats or not set(formats) <= {"mp4", "gif"} or len(set(formats)) != len(formats):
        raise ValueError("Choose mp4, gif, or both once each")
    if not np.isfinite(fps) or not np.isfinite(dpi) or fps <= 0 or dpi <= 0:
        raise ValueError("FPS and DPI must be positive and finite")
    if len(post.frames) < 2:
        raise ValueError("Animation needs at least two saved frames")
    if "LIC" in modes and post.diagnostics[["min_detF", "display_min_detF"]].min().min() <= 0:
        raise ValueError("P1 inversion in the saved history prevents a complete LIC export")
    ffmpeg = _ffmpeg() if "mp4" in formats else None
    folder = post.run["output"] / "animations"
    if save:
        folder.mkdir(parents=True, exist_ok=True)
    style = "presentation" if presentation else "annotated"
    prefix = "orientation"
    if any(parent.name.endswith("_G4_anchoring_sweep") for parent in folder.parents):
        from geometry_workflow import sweep_case_name

        anchor = post.run["anchoring"]
        prefix = sweep_case_name(anchor.get("beta"))
    paths = []
    for mode in modes:
        outputs = {fmt: folder / f"{prefix}_{mode}_{style}.{fmt}" for fmt in formats}
        with ExitStack() as cleanup:
            staged = {}
            for fmt, output in outputs.items():
                # Stage beside the final movie so verified replacement stays on one filesystem.
                with NamedTemporaryFile(dir=folder if save else None, prefix=f".{output.stem}_",
                                        suffix=f".pending.{fmt}", delete=False) as file:
                    path = Path(file.name)
                    cleanup.callback(path.unlink, missing_ok=True)
                    staged[fmt] = path
            fig, ax, clock = _animation_figure(post, mode, presentation)
            rc = {"animation.ffmpeg_path": ffmpeg} if ffmpeg else {}
            try:
                with mpl.rc_context(rc), ExitStack() as stack:
                    writers = []
                    for fmt, path in staged.items():
                        writer = (FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p",
                                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"])
                                  if fmt == "mp4" else PillowWriter(fps=fps))
                        stack.enter_context(writer.saving(fig, str(path), dpi=dpi))
                        writers.append(writer)
                    for index, frame in enumerate(post.frames):
                        ax.clear()
                        post.draw_orientation(ax, frame, mode, presentation=presentation)
                        time_label = f"t = {frame['t']:.9g}"
                        clock.set_text(f"{post.run['label']} | {time_label}" if presentation else time_label)
                        for writer in writers:
                            writer.grab_frame()
                        if index % 20 == 0:
                            print(f"{mode}: frame {index + 1}/{len(post.frames)}")
            finally:
                plt.close(fig)
            for path in staged.values():
                _verify_export(path, len(post.frames), ffmpeg)
            for fmt, path in staged.items():
                output = path
                if save:
                    output = outputs[fmt]
                    path.replace(output)
                    paths.append(output)
                if show:
                    from IPython.display import Image, Video, display

                    display(Video(str(output), embed=True) if fmt == "mp4"
                            else Image(data=output.read_bytes(), format="gif"))
                print(f"{outputs[fmt].name}: decoded {len(post.frames)} frames at {fps:g} fps")
    return paths


def _initial_values(frame, low_s):
    def uniform_value(key):
        values = frame[key]
        return (f"{values[0]:g}" if np.allclose(values, values[0])
                else f"[{values.min():g}, {values.max():g}]")

    q_values = " / ".join(uniform_value(key) for key in ("Qxx", "Qxy", "S"))
    theta = 0.5 * np.arctan2(frame["Qxy"], frame["Qxx"])
    if np.any(frame["S"] < low_s):
        return q_values, "Unavailable (low S)", "Unavailable (low S)"
    if not np.allclose(np.exp(2j * theta), np.exp(2j * theta[0])):
        return q_values, "Nonuniform", "Nonuniform"
    # Anatomical pennation is acute to the longitudinal solver y-axis.
    pennation = np.degrees(np.arccos(np.clip(abs(np.sin(theta[0])), 0, 1)))
    return q_values, f"{pennation:.4g}°", f"{np.degrees(theta[0]):.4g}°"


def diagnostic_report(post, mode, *, save, show, dpi, output_path=None):
    """One-page companion report using this run's verified files and diagnostics."""
    if not (save or show):
        return None
    _validate_modes((mode,))
    from matplotlib.patches import Rectangle

    run, data, options = post.run, post.diagnostics, post.options
    meta, g, anchor = run["metadata"], run["geometry"], run["anchoring"]
    last = post.frames[-1]
    q_values, anatomical, solver_angle = _initial_values(post.frames[0], options.low_s)
    original = meta["bc_mode"] == "original"
    peak = original and np.isclose(post.times[-1], meta["T"] / 2)
    inversion = bool((data.min_detF <= 0).any())
    flagged = bool((data.max_strain > options.strain_limit).any() or (data.max_grad > options.gradient_limit).any())
    description = ("Whole-wall loading to its peak" if peak else "Original whole-wall loading") if original else "Distal longitudinal loading"

    def param(key):
        return f"{meta[key]:g}" if key in meta else "Unavailable"

    def metric(key, *, minimum=False, format_spec=".4g", factor=1):
        values = data[key].dropna()
        if values.empty:
            return "Unavailable"
        result = values.min() if minimum else values.max()
        return format(result * factor, format_spec)

    # The reviewed one-page A4 layout is arranged in typographic points.
    fig = plt.figure(figsize=(595 / 72, 842 / 72), facecolor="white")
    ink, teal, muted = "#172F3A", "#086C69", "#435963"

    def text(x, y, value, size=9, color=ink, bold=False, align="left"):
        fig.text(x / 595, 1 - y / 842, value, fontsize=size, va="center", ha=align,
                 color=color, fontweight="bold" if bold else "normal")

    def box(x, y, width, height, color):
        fig.add_artist(Rectangle((x / 595, 1 - (y + height) / 842), width / 595, height / 842,
                                 transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=-1))

    def section(y, title):
        text(32, y, title, 10, teal, True)
        box(32, y + 8, 531, 0.7, "#B9D2D1")

    def columns(start, left, right):
        for x, rows in ((32, left), (307, right)):
            for index, (name, value) in enumerate(rows):
                y = start + 13.5 * index
                text(x, y, name, 8.3, muted)
                text(x + 256, y, value, 8.3, ink, True, "right")

    box(32, 21, 28, 3, teal)
    text(32, 36, f"NEMATIC ORIENTATION   /   {mode}", 9, teal, True)
    text(563, 36, description, 8.5, muted, False, "right")
    text(32, 60, str(run["label"])[:66], 16, ink, True)
    text(32, 82, f"{run['model_stage']}    |    {len(post.times)} saved frames    |    "
         f"t = {post.times[0]:g} to {last['t']:g}", 8.5, muted)

    section(103, "Model and loading parameters")
    columns(120,
            [("Strain coupling  γ", param("gamma")), ("Effective activity  ζeff", param("zeta_eff")),
             ("Bare activity  ζ = γ + ζeff", f"{meta['gamma'] + meta['zeta_eff']:g}"),
             ("Nominal strain  ε₀ / wall amplitude  d₀",
              f"{param('epsilon0')} / {param('d0')}" if original else "N/A (distal loading)"),
             ("Pulse duration / end time / Δt", " / ".join(param(k) for k in ("T", "t_end", "dt")))],
            [("A / K / Γ", " / ".join(param(k) for k in ("A", "K", "Gamma"))),
             ("E / ν / ξ", " / ".join(param(k) for k in ("E", "nu", "xi"))),
             ("Corotation  λc", param("lambda_coupling")), ("Save every (steps)", param("save_every")),
             ("Distal amplitude / length", "N/A (whole wall)" if original else
              f"{param('distal_amplitude')} / {param('distal_length')}")])

    section(191, "Undeformed geometry and boundary conditions")
    preferred = anchor.get("preferred_q")
    preferred_order = anchor.get("preferred_order")
    preferred_pennation = anchor.get("preferred_pennation_deg")
    if preferred is not None:
        qxx, qxy = preferred
        preferred = f"{qxx:g} / {qxy:g}"
        if preferred_order is None:
            preferred_order = np.hypot(qxx, qxy)
        if post.preferred_boundary_angle is not None:
            angle = np.degrees(post.preferred_boundary_angle)
            preferred += f" ({angle:.4g}°)"
            if preferred_pennation is None:
                preferred_pennation = 90 - abs(angle)
    elif "preferred_angle_deg" in anchor:
        preferred = f"{anchor['preferred_angle_deg']:g}°"
    strength = anchor.get("strength")
    strength_values = "Unavailable"
    if anchor["type"] == "hard":
        strength_values = "N/A (Dirichlet)"
    elif strength is not None:
        beta, extrapolation = anchor.get("beta"), anchor.get("extrapolation_length")
        beta_text = f"{beta:g}" if beta is not None else "Unavailable"
        length_text = f"{extrapolation:g}" if extrapolation is not None else "Unavailable"
        if strength == 0 and meta["K"] > 0:
            length_text = "∞"
        strength_values = f"{strength:g} / {beta_text} / {length_text}"
    targets = g["mesh_targets"]
    reference = g.get("anatomical_reference")
    reference_dimensions = "Unavailable"
    if reference:
        reference_dimensions = (f"{reference['belly_length_mm']:g} / {reference['fascicle_length_mm']:g} / "
                                f"{reference['thickness_mm']:g} mm at {reference['pennation_deg']:g}°")
    columns(208,
            [("Geometry", g["version"]), ("Thickness L / H", f"{g['L']:.6g} / {g['H']:.6g}"),
             ("Longitudinal extent / ratio", f"{g['longitudinal_extent']:.6g} / {g['aspect_ratio']:.6g}"),
             ("Lower slant Δy / solver angle", f"{g['lower_offset']:.5g} / {g['lower_angle_deg']:.5g}°"),
             ("Upper slant Δy / solver angle", f"{g['upper_offset']:.5g} / {g['upper_angle_deg']:.5g}°"),
             ("Vertices / triangle cells", f"{g['vertices']:,} / {g['cells']:,}"),
             ("Measured element edge range", f"{g['edge_min']:.4g} – {g['edge_max']:.4g}"),
             ("Reference belly / fascicle / thickness", reference_dimensions)],
            [("Initial anatomical / solver angle", f"{anatomical} / {solver_angle}" if anatomical != solver_angle
              or anatomical.endswith("°") else anatomical), ("Initial Qxx / Qxy / S", q_values),
             ("Mechanical BC", meta["bc_mode"]), ("Orientational anchoring", anchor["type"]),
             ("Preferred boundary Q or angle", preferred or "Unavailable"),
             ("W / WL/K / K/W", strength_values),
             ("Gmsh tip / bulk target sizes", f"{targets['LC_TIP']:.4g} / {targets['LC_BULK']:.4g}"
              if {"LC_TIP", "LC_BULK"} <= targets.keys() else "Unavailable"),
             ("Gmsh refine / transition radii", f"{targets['R_REFINE']:.4g} / {targets['R_TRANSITION']:.4g}"
              if {"R_REFINE", "R_TRANSITION"} <= targets.keys() else "Unavailable")])
    bc = (r"At $x=0$, the whole wall follows $u=(0,d(t))$. The wall at $x=L$ is fixed. Other edges are traction-free."
          if original else r"The wall at $x=0$ is fixed. A smooth profile moves the distal segment at $x=L$.")
    if preferred_order is not None and preferred_pennation is not None:
        tags = ", ".join(str(tag) for tag in anchor.get("boundary_tags", ()))
        if "boundary_tags" in anchor and not tags:
            tags = "none"
        text(32, 316, f"Preferred order {preferred_order:g}   |   Preferred anatomical pennation "
             f"{preferred_pennation:g}°   |   Anchored tags {tags or 'unavailable'}", 8.4, muted)
    text(32, 328, bc, 8.4)
    if original:
        law = (r"$d(t)=d_0\sin(\pi t/T)$ up to $T/2$. Loading stops before unloading." if peak
               else r"$d(t)=d_0\sin(\pi t/T)$ for $0\leq t\leq T$, then zero.")
        text(32, 340, law, 8.4)

    section(355, "Final saved orientation")
    text(563, 355, f"Saved t = {last['t']:g}", 8.5, muted, False, "right")
    ax = fig.add_axes([32 / 595, 1 - 460 / 842, 531 / 595, 93 / 842])
    text(32, 471, f"Horizontal view, display rotation only   |   Deformation scale {options.deformation_scale:g}", 8.4, muted)
    box(32, 479, 9, 9, LOW_ORDER_COLOR)
    text(47, 484, f"Light grey marks unreliable orientation where S or interpolated |Q| is below {options.low_s:g}.", 8.4)
    text(32, 498, ("LIC streaks show local nematic alignment. They do not track individual muscle fascicles."
                  if mode == "LIC" else "Headless segments show the local nematic axis."), 8.4)

    section(519, "Numerical diagnostics   /   all saved times")
    angle = metric("masked_mean_abs_dtheta", factor=180 / np.pi, format_spec=".2f")
    rows = [("Displacement magnitude", "Maximum", metric("max_u")),
            ("P1 strain norm", "Maximum", metric("max_strain")),
            ("P1 displacement-gradient norm", "Maximum", metric("max_grad")),
            ("P1 determinant det(F)", "Minimum", metric("min_detF", minimum=True)),
            (f"Reference area with strain norm > {options.strain_limit:g}", "Maximum",
             metric("strain_area_fraction", format_spec=".2%")),
            ("Reconstructed inversion", "Any frame", "Yes" if inversion else "No"),
            ("Nematic order S", "Minimum", metric("min_S", minimum=True)),
            (f"Low-order area fraction  (S < {options.low_s:g})", "Maximum",
             metric("low_order_area_fraction", format_spec=".2%")),
            ("Area-weighted mean |Δθ|, low S excluded", "Maximum", angle + "°" if angle != "Unavailable" else angle)]
    for index, (name, scope, value) in enumerate(rows):
        y = 538 + 15.5 * index
        if index % 2 == 0:
            box(32, y - 7, 531, 15, "#EFF5F5")
        text(39, y, name, 8.5)
        text(365, y, scope, 8.3, muted)
        text(555, y, value, 8.7, ink, True, "right")
    text(32, 679, "Order fractions and angle means use reference-area weights. Angle changes are relative to the initial field.", 8.2, muted)
    box(32, 692, 531, 64, "#F7F1E4")
    text(42, 705, "Interpretation", 9, "#855312", True)
    text(42, 720, "Mechanical diagnostics use saved P1 displacement. The solver uses P2 displacement elements.", 8.4)
    note = ("Reconstructed inversion limits physical interpretation." if inversion else
            "Large local strains or gradients limit physical interpretation of this small-strain model." if flagged else
            "Check deformation and low-order regions before interpreting local orientation.")
    text(42, 736, note, 8.4)
    if data.low_order_area_fraction.max() > 0:
        text(42, 748, "Low order occurs in at least one saved frame. Director-change averages exclude those regions.", 8.2)
    text(32, 774, "Sources", 8.5, teal, True)
    text(32, 789, "Saved parameters, XDMF mesh and NPZ snapshots from this run", 8.3, muted)
    text(32, 805, f"H source: {g['H_source']}   |   Raw folder: {run['raw'].name}"[:115], 8.3, muted)
    path = None
    if save:
        path = output_path if output_path is not None else run["output"] / "diagnostics" / f"orientation_{mode}_parameters.pdf"
    try:
        try:
            post.draw_orientation(ax, last, mode, presentation=True)
        except RuntimeError as error:
            # Invalid overlapping display triangles must not suppress the diagnostic report.
            ax.clear()
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Orientation unavailable: invalid display triangulation", ha="center")
            warnings.warn(str(error), stacklevel=2)
        _finish_figure(fig, path, show=show, dpi=dpi)
    finally:
        plt.close(fig)
    return path
