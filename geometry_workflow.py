"""Mesh inspection and saved-run verification for the geometry notebook."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


SCHEMA_VERSION = 1
WEAK_ANCHORING_STAGE = "G4_weak_anchoring"
FRAME_FIELDS = ("u", "Qxx", "Qxy", "theta", "S", "von_mises")
SOLVER_PARAMETERS = (
    "E", "nu", "xi", "A", "K", "Gamma", "gamma", "zeta_eff", "lambda_coupling",
    "d0", "T", "bc_mode", "distal_length", "distal_amplitude", "dt", "t_end", "save_every",
)


def boundary_edges(triangles):
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Invalid triangle connectivity: an edge has more than two cells")
    return unique[counts == 1]


def _coordinate_order(coords):
    # Keep nearly vertical or horizontal edges in the same order when the
    # saved P1 coordinates carry interpolation roundoff.
    rounded = np.round(coords, 10)
    return np.lexsort((rounded[:, 1], rounded[:, 0]))


def _mesh_records(coords, triangles):
    if (coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3
            or not np.isfinite(coords).all()
            or len(np.unique(coords, axis=0)) != len(coords)):
        raise ValueError("Expected distinct finite 2D vertices")
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or not np.issubdtype(triangles.dtype, np.integer)
            or triangles.min() < 0 or triangles.max() >= len(coords)
            or np.any(np.linalg.det(coords[triangles[:, 1:]] - coords[triangles[:, :1]]) == 0)):
        raise ValueError("Invalid triangular mesh connectivity")
    order = _coordinate_order(coords)
    sorted_cells = np.sort(np.argsort(order)[triangles], axis=1)
    return coords[order], sorted_cells[np.lexsort(sorted_cells.T[::-1])]


def _same_mesh(coords, triangles, other_coords, other_triangles):
    points, cells = _mesh_records(coords, triangles)
    other_points, other_cells = _mesh_records(other_coords, other_triangles)
    return (points.shape == other_points.shape
            and np.allclose(points, other_points, atol=1e-12, rtol=0)
            and np.array_equal(cells, other_cells))


def _array_digest(*arrays):
    digest = sha256()
    for array in arrays:
        if np.issubdtype(array.dtype, np.floating):
            array = np.round(array, 12).astype("<f8")
            array[array == 0] = 0  # Canonicalize signed zero.
        else:
            array = array.astype("<i8")
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _mesh_digest(coords, triangles):
    return _array_digest(*_mesh_records(coords, triangles))


def _facet_digest(coords, edges, tags):
    if (edges.ndim != 2 or edges.shape[1] != 2 or not len(edges)
            or not np.issubdtype(edges.dtype, np.integer)
            or edges.min() < 0 or edges.max() >= len(coords)
            or tags.shape != (len(edges),) or not np.issubdtype(tags.dtype, np.integer)):
        raise ValueError("Invalid saved boundary facet tags")
    indices = np.argsort(_coordinate_order(coords))
    rows = np.column_stack((np.sort(indices[edges], axis=1), tags))
    return _array_digest(rows[np.lexsort(rows.T[::-1])])


def _geometry(coords, triangles, *, version=None, height=None, mesh_targets=None):
    low, high = coords.min(axis=0), coords.max(axis=0)
    width, extent = high - low
    left = coords[np.isclose(coords[:, 0], low[0], atol=1e-10, rtol=0), 1]
    right = coords[np.isclose(coords[:, 0], high[0], atol=1e-10, rtol=0), 1]
    lower = right.min() - left.min()
    upper = right.max() - left.max()
    upper_right_y = float(right.max())
    if height is not None and not np.isclose(height, upper_right_y, atol=1e-10, rtol=0):
        raise ValueError("H does not match the mesh's upper-right y-coordinate")
    if version is None:
        version = "legacy_unclassified"
        if np.allclose([width, right.min(), lower], [1, 0, 1]):
            if np.isclose(extent, 6) and np.isclose(upper, 0):
                version = "G0_original"
            elif np.isclose(extent, 222 / 19.5):
                if np.isclose(upper, 0):
                    version = "G1_aspect_ratio"
                elif np.isclose(upper, 1):
                    version = "G2_parallel_boundaries"
    points = coords[triangles]
    sizes = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=2)
    return dict(version=version, L=float(width), H=upper_right_y,
                H_source="upper-right y from mesh",
                longitudinal_extent=float(extent), aspect_ratio=float(extent / width),
                lower_offset=float(lower), upper_offset=float(upper),
                lower_angle_deg=float(np.degrees(np.arctan2(lower, width))),
                upper_angle_deg=float(np.degrees(np.arctan2(upper, width))),
                vertices=len(coords), cells=len(triangles), edge_min=float(sizes.min()),
                edge_max=float(sizes.max()), mesh_targets=mesh_targets or {})


def describe_mesh(mesh, facet_tags, *, version, height, mesh_targets):
    """Use actual P1 geometry indices for the tagged facets in serial."""
    from dolfinx.mesh import entities_to_geometry

    coords = mesh.geometry.x[:, :2].copy()
    triangles = mesh.geometry.dofmap.reshape(-1, 3).copy()
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    edges = entities_to_geometry(mesh, fdim, facet_tags.indices, False)
    tagged_edges = np.sort(edges, axis=1)
    outer = boundary_edges(triangles)
    if not np.array_equal(tagged_edges[np.lexsort(tagged_edges.T[::-1])], outer):
        raise ValueError("Physical facet tags do not cover the generated exterior exactly")
    geometry = _geometry(coords, triangles, version=version, height=height,
                         mesh_targets=mesh_targets)
    upper_offsets = {"G1_aspect_ratio": 0.0, "G2_parallel_boundaries": 1.0}
    expected = None
    if version == "G3_anatomical_pennation":
        from mesh_gen import ANATOMICAL_REFERENCE, ASPECT_RATIO, H, L, SLANT

        expected = [L, H, ASPECT_RATIO * L, SLANT, SLANT]
        geometry["anatomical_reference"] = ANATOMICAL_REFERENCE.copy()
    elif version in upper_offsets:
        expected = [1.0, 222 / 19.5 - 1, 222 / 19.5, 1.0, upper_offsets[version]]
    if expected is not None and not np.allclose(
        [geometry[key] for key in ("L", "H", "longitudinal_extent", "lower_offset", "upper_offset")],
        expected, atol=1e-10, rtol=0,
    ):
        raise ValueError(f"Generated mesh does not match the {version} reference dimensions and slants")
    return dict(coords=coords, triangles=triangles, boundary=outer, tagged_edges=edges,
                tags=facet_tags.values.copy(), geometry=geometry)


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, data):
    temporary = path.with_suffix(".pending.json")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _identity_digest(identity):
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _slug(value):
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_-")
    if not name:
        raise ValueError("Use a descriptive case and geometry identifier")
    return name[:64]


def _number(value):
    return f"{value:g}".replace("-", "m").replace(".", "p").replace("+", "")


def sweep_case_name(beta):
    if beta is None:
        return "hard_anchoring"
    return "beta_0_free" if beta == 0 else f"beta_{_number(beta)}"


def _case_name(label, parameters, anchoring, digest, initial_q=None):
    epsilon = parameters["d0"] / (2 * parameters["L"])
    amplitude = (f"eps_{_number(epsilon)}" if parameters["bc_mode"] == "original"
                 else f"distal_amp_{_number(parameters['distal_amplitude'])}")
    orientation = ""
    if initial_q is not None:
        angle = np.degrees(0.5 * np.arctan2(initial_q[1], initial_q[0]))
        orientation = f"_theta_{_number(angle)}"
    return (f"{_slug(label)}_gamma_{_number(parameters['gamma'])}_zeff_"
            f"{_number(parameters['zeta_eff'])}_{amplitude}{orientation}_{_slug(anchoring)}_{digest[:12]}")


def _steps(metadata):
    dt, end, every = (metadata[key] for key in ("dt", "t_end", "save_every"))
    if not (np.isfinite(dt) and dt > 0 and np.isfinite(end) and end >= 0
            and type(every) is int and every > 0):
        raise ValueError("Invalid saved time-stepping parameters")
    last = round(end / dt)
    return sorted({0, last, *range(every, last + 1, every)})


def _read_frames(raw, metadata):
    steps = _steps(metadata)
    files = sorted((raw / "snapshots").glob("step_*.npz"))
    # Compare names without lexical ordering assumptions at six-digit steps.
    expected = [raw / "snapshots" / f"step_{step:05d}.npz" for step in steps]
    if set(files) != set(expected):
        raise ValueError("Saved snapshots do not match the complete expected step sequence")
    coords = triangles = None
    frames = []
    for step, path in zip(steps, expected):
        with np.load(path, allow_pickle=False) as data:
            frame = {key: data[key] for key in FRAME_FIELDS}
            frame["t"] = float(data["t"].item())
            xy = data["coords"]
            if coords is None:
                coords, triangles = xy, data["connectivity"]
            if not np.isclose(frame["t"], step * metadata["dt"], atol=1e-8, rtol=0):
                raise ValueError(f"Saved time does not match the step in {path.name}")
            if (not np.array_equal(xy, coords) or frame["u"].shape != coords.shape
                    or any(frame[key].shape != (len(coords),) for key in FRAME_FIELDS if key != "u")
                    or not all(np.isfinite(value).all() for value in frame.values())
                    or np.any(frame["S"] < 0) or np.any(frame["von_mises"] < 0)):
                raise ValueError(f"Invalid coordinates or field values in {path.name}")
            frames.append(frame)
    times = np.array([frame["t"] for frame in frames])
    if np.any(np.diff(times) <= 0):
        raise ValueError("Saved frame times must increase strictly")
    return coords, triangles, frames, times


def _read_xdmf_mesh(raw):
    from dolfinx.io import XDMFFile
    from mpi4py import MPI

    with XDMFFile(MPI.COMM_WORLD, str(raw / "fields.xdmf"), "r") as xdmf:
        mesh = xdmf.read_mesh(name="mesh")
    return mesh.geometry.x[:, :2].copy(), mesh.geometry.dofmap.reshape(-1, 3).copy()


def _verify_parameters(metadata):
    required = set(SOLVER_PARAMETERS) - {"bc_mode", "distal_length", "distal_amplitude"}
    if metadata.get("bc_mode") == "distal_longitudinal":
        required.update(("distal_length", "distal_amplitude"))
    if metadata.get("bc_mode") not in {"original", "distal_longitudinal"}:
        raise ValueError("Saved mechanical BC configuration is missing or unsupported")
    for key in required | {"L", "epsilon0"}:
        if key not in metadata or not isinstance(metadata[key], (int, float)) or not np.isfinite(metadata[key]):
            raise ValueError(f"Invalid or missing saved parameter {key}")
    if metadata["L"] <= 0 or not np.isclose(metadata["epsilon0"], metadata["d0"] / (2 * metadata["L"])):
        raise ValueError("Inconsistent saved thickness or nominal loading amplitude")
    if "zeta" in metadata and not np.isclose(metadata["zeta"], metadata["gamma"] + metadata["zeta_eff"]):
        raise ValueError("Inconsistent saved bare activity")


def _verify_managed(raw, metadata, coords, saved_mesh, frames, boundary):
    workflow = metadata["workflow"]
    identity = workflow["identity"]
    anchoring = identity["anchoring"]
    if (workflow["schema_version"] != SCHEMA_VERSION or workflow["id"] != _identity_digest(identity)
            or any(metadata.get(key) != value for key, value in identity["parameters"].items())
            or set(identity["parameters"]) != set(SOLVER_PARAMETERS) | {"L"}
            or metadata["geometry"] != identity["geometry"]
            or any(metadata["anchoring"].get(key) != value for key, value in anchoring.items())
            or metadata.get("anchoring_mode", anchoring["type"]) != anchoring["type"]
            or metadata.get("W_anch", anchoring["strength"]) != anchoring["strength"]
            or metadata.get("initial_q", identity["initial_q"]) != identity["initial_q"]
            or identity["mesh_digest"] != _mesh_digest(*saved_mesh)):
        raise ValueError("Saved run identity does not match its parameters or mesh")
    with np.load(raw / "boundary_tags.npz", allow_pickle=False) as data:
        tag_coords, edges, tags = (data[key] for key in ("coords", "edges", "tags"))
    if (_facet_digest(tag_coords, edges, tags) != identity["facet_digest"]
            or tag_coords.shape != coords.shape or not np.allclose(
                tag_coords[_coordinate_order(tag_coords)], coords[_coordinate_order(coords)], atol=1e-12, rtol=0)):
        raise ValueError("Saved physical facet tags do not match the run mesh or identity")
    vertex_map = _coordinate_order(coords)[np.argsort(_coordinate_order(tag_coords))]
    edges = vertex_map[edges]
    outer = np.sort(edges, axis=1)
    if not np.array_equal(outer[np.lexsort(outer.T[::-1])], boundary):
        raise ValueError("Saved facet tags do not cover the exterior exactly")
    initial = np.column_stack((frames[0]["Qxx"], frames[0]["Qxy"]))
    if not np.allclose(initial, identity["initial_q"], atol=1e-10, rtol=0):
        raise ValueError("Initial Q snapshot does not match the saved run identity")
    if anchoring["type"] == "hard":
        anchored = np.unique(edges[np.isin(tags, anchoring["boundary_tags"])])
        qxx, qxy = anchoring["preferred_q"]
        if not len(anchored) or any(
            not (np.allclose(frame["Qxx"][anchored], qxx, atol=1e-9, rtol=0)
                 and np.allclose(frame["Qxy"][anchored], qxy, atol=1e-9, rtol=0))
            for frame in frames[1:]
        ):
            raise ValueError("Saved boundary Q does not match the declared hard anchoring")
    return edges, tags


def _legacy_wall_facets(coords, boundary, width):
    """Recover the lateral walls only when both vertical sides are unambiguous."""
    if not np.allclose([coords[:, 0].min(), coords[:, 0].max()], [0, width], atol=1e-10, rtol=0):
        return {}
    walls = {}
    for wall, x in (("actuated", 0), ("fixed", width)):
        at_wall = np.isclose(coords[:, 0], x, atol=1e-10, rtol=0)
        edges = boundary[at_wall[boundary].all(axis=1)]
        if not len(edges):
            return {}
        intervals = np.sort(coords[edges, 1], axis=1)
        intervals = intervals[np.argsort(intervals[:, 0])]
        y = coords[at_wall, 1]
        if (not np.allclose(intervals[1:, 0], intervals[:-1, 1], atol=1e-10, rtol=0)
                or not np.allclose([intervals[0, 0], intervals[-1, 1]], [y.min(), y.max()],
                                   atol=1e-10, rtol=0)):
            return {}
        walls[wall] = edges
    return walls


def _verified_run(raw, *, status="finished"):
    if _read_json(raw / "experiment_status.json").get("status") != status:
        raise ValueError(f"Expected a {status} run at {raw}")
    metadata = _read_json(raw / "parameters.json")
    _verify_parameters(metadata)
    coords, triangles, frames, times = _read_frames(raw, metadata)
    saved_mesh = _read_xdmf_mesh(raw)
    if not _same_mesh(coords, triangles, *saved_mesh):
        raise ValueError("Snapshot coordinates or topology differ from the saved XDMF mesh")
    boundary = boundary_edges(triangles)
    managed = "workflow" in metadata
    if managed:
        from mesh_gen import TAG_ACTUATED, TAG_FIXED

        edges, tags = _verify_managed(raw, metadata, coords, saved_mesh, frames, boundary)
        wall_facets = {"actuated": edges[tags == TAG_ACTUATED], "fixed": edges[tags == TAG_FIXED]}
        saved = metadata["geometry"]
        geometry = _geometry(*saved_mesh, version=saved["version"], height=saved["H"],
                             mesh_targets=saved["mesh_targets"])
        if "anatomical_reference" in saved:
            geometry["anatomical_reference"] = saved["anatomical_reference"]
        for key in ("L", "longitudinal_extent", "aspect_ratio", "lower_offset", "upper_offset",
                    "lower_angle_deg", "upper_angle_deg", "vertices", "cells", "edge_min", "edge_max"):
            if not np.isclose(saved[key], geometry[key], atol=1e-12, rtol=0):
                raise ValueError(f"Saved geometry metadata differs from the mesh for {key}")
    else:
        geometry = _geometry(*saved_mesh)
        wall_facets = _legacy_wall_facets(coords, boundary, metadata["L"])
    if not np.isclose(geometry["L"], metadata["L"], atol=1e-12, rtol=0):
        raise ValueError("Saved thickness differs from the actual mesh")
    anchoring = metadata.get("anchoring") or {"type": "Unavailable (legacy metadata)"}
    if isinstance(anchoring, str):
        anchoring = {"type": anchoring}
    return dict(raw=raw, label=metadata.get("case_label", raw.name), metadata=metadata,
                geometry=geometry, anchoring=anchoring, coords=coords, triangles=triangles,
                model_stage=metadata.get("model_stage", geometry["version"]),
                boundary=boundary, wall_facets=wall_facets, frames=frames, times=times)


def open_saved_run(path, output_root):
    """Open an explicit completed run, independent of the current mesh generator."""
    raw = Path(path).resolve()
    if (raw / "raw").is_dir():
        raw = raw / "raw"
    result = _verified_run(raw)
    root = Path(output_root).resolve()
    if ("workflow" in result["metadata"] and raw.name == "raw" and raw.is_relative_to(root)):
        directory = raw.parent
    else:
        # A legacy source never becomes an automatic match for a managed simulation.
        fingerprint = _identity_digest({"source": str(raw), "parameters": result["metadata"],
                                        "mesh": _mesh_digest(result["coords"], result["triangles"])})
        name = _case_name(result["label"], result["metadata"], "imported", fingerprint)
        directory = root / _slug(result["model_stage"]) / name
    return dict(result, output=directory)


def run_or_reuse(output_root, label, revision, params, mesh_bundle, model, *, execute, case_root=None):
    """Resolve one immutable raw run by full identity, optionally invoking the solver."""
    import mesh_gen
    from solver import HARD_ANCHORING, INITIAL_Q, run

    geometry = model["geometry"]
    parameter_values = asdict(params)
    parameters = {key: parameter_values[key] for key in SOLVER_PARAMETERS}
    parameters["L"] = float(mesh_gen.L)
    _steps(parameters)
    anchoring = params.anchoring_metadata()
    # Keep the original hard-run identity. The added hard-mode metadata is descriptive.
    identity_anchoring = HARD_ANCHORING if params.anchoring_mode == "hard" else anchoring
    stage = geometry["version"] if params.anchoring_mode == "hard" else WEAK_ANCHORING_STAGE
    identity = dict(parameters=parameters, geometry=geometry, initial_q=list(INITIAL_Q),
                    anchoring=identity_anchoring, mesh_digest=_mesh_digest(model["coords"], model["triangles"]),
                    facet_digest=_facet_digest(model["coords"], model["tagged_edges"], model["tags"]))
    digest = _identity_digest(identity)
    anchoring_name = anchoring["type"]
    if params.anchoring_mode == "weak":
        beta = anchoring["beta"]
        anchoring_name = f"weak_beta_{_number(beta)}" if beta is not None else f"weak_W_{_number(params.W_anch)}"
    managed_name = _case_name(label, parameters, anchoring_name, digest, INITIAL_Q)
    managed_root = Path(output_root).resolve() / _slug(stage)
    base = managed_root / managed_name if case_root is None else Path(case_root).resolve()
    directory = base
    if revision:
        directory = base.with_name(f"{base.name}_rev_{_slug(revision)}")
    sweep_reuse = case_root is not None and not revision
    candidates = [directory]
    if sweep_reuse:
        candidates.extend(sorted(base.parent.glob(f"{base.name}_rev_*")))
        for root, name in ((base, digest[:12]), (managed_root, managed_name)):
            candidates.append(root / name)
            candidates.extend(sorted(root.glob(f"{name}_rev_*")))
    running = []
    for candidate in dict.fromkeys(candidates):
        saved_raw = candidate / "raw"
        if not saved_raw.exists():
            continue
        try:
            if sweep_reuse:
                status = _read_json(saved_raw / "experiment_status.json").get("status")
                if status == "running":
                    running.append(saved_raw)
                if status in {"running", "incomplete"}:
                    continue
                if status == "finished":
                    saved_workflow = _read_json(saved_raw / "parameters.json").get("workflow", {})
                    if saved_workflow.get("id") != digest:
                        continue
            existing = _verified_run(saved_raw)
            if (existing["metadata"].get("workflow", {}).get("identity") != identity
                    or not _same_mesh(existing["coords"], existing["triangles"],
                                      model["coords"], model["triangles"])):
                raise ValueError("Current mesh, parameters, initial Q or anchoring differ")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            raise ValueError(f"Existing raw data at {saved_raw} cannot be reused. "
                             f"Verification: {error}") from error
        return dict(existing, output=candidate)
    if not execute:
        print(f"No completed compatible run for {directory}. Set LOAD_RUN or enable RUN_SIMULATION.")
        return None
    if running:
        raise ValueError(f"A matching simulation is marked running at {running[0]}")
    if sweep_reuse:
        # A separate revision preserves existing raw runs at this strength.
        attempt = 2
        while (directory / "raw").exists():
            revision = str(attempt)
            directory = base.with_name(f"{base.name}_rev_{revision}")
            attempt += 1

    raw = directory / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    started = _timestamp()
    status_path = raw / "experiment_status.json"
    _write_json(status_path, dict(status="running", started_at=started))
    try:
        mesh, cell_tags, facet_tags = mesh_bundle
        run(replace(params, outdir=str(raw)), mesh=mesh, cell_tags=cell_tags, facet_tags=facet_tags)
        metadata_path = raw / "parameters.json"
        metadata = _read_json(metadata_path)
        metadata.update(case_label=label, geometry=geometry, model_stage=stage,
                        zeta=params.gamma + params.zeta_eff,
                        workflow=dict(schema_version=SCHEMA_VERSION, id=digest, identity=identity,
                                      revision=revision, started_at=started))
        _write_json(metadata_path, metadata)
        np.savez(raw / "boundary_tags.npz", coords=model["coords"],
                 edges=model["tagged_edges"], tags=model["tags"])
        result = _verified_run(raw, status="running")
        _write_json(status_path, dict(status="finished", started_at=started, finished_at=_timestamp()))
    except BaseException as error:
        _write_json(status_path, dict(status="incomplete", started_at=started,
                                      stopped_at=_timestamp(), error=str(error)))
        raise
    return dict(result, output=directory)


def run_anchoring_sweep(output_root, label, params, mesh_bundle, model, beta_values, *,
                       include_hard, execute):
    """Vary only the orientational boundary condition on a shared reference mesh."""
    from mesh_gen import L

    betas = sorted(float(beta) for beta in beta_values)
    if not betas or not all(np.isfinite(beta) and beta >= 0 for beta in betas):
        raise ValueError("BETA_VALUES must contain finite, nonnegative strengths")
    names = [sweep_case_name(beta) for beta in betas]
    if len(set(names)) != len(names):
        raise ValueError("Use distinct strengths with distinct case names in BETA_VALUES")
    if params.bc_mode != "original" or params.zeta_eff != 0:
        raise ValueError("The anchoring comparison requires original mechanical BCs and zeta_eff = 0")
    if not (np.isfinite(params.K) and params.K > 0):
        raise ValueError("The beta sweep requires a finite, positive Frank K")
    cases = {name: replace(params, anchoring_mode="free" if beta == 0 else "weak",
                           W_anch=beta * params.K / L)
             for name, beta in zip(names, betas)}
    if include_hard:
        cases[sweep_case_name(None)] = replace(params, anchoring_mode="hard", W_anch=0.0)
    directory = Path(output_root).resolve() / f"{_slug(label)}_G4_anchoring_sweep"
    saved = {}
    for name, case in cases.items():
        print(f"Anchoring sweep | {name}")
        result = run_or_reuse(output_root, label, "", case, mesh_bundle, model,
                              execute=execute, case_root=directory / name)
        if result is not None:
            saved[name] = result["raw"]
    return directory, list(cases), saved
