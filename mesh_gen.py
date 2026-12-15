"""
mesh_gen.py -- Gmsh Python API mesh generator for the parallelogram
"active nematic in an elastic solid" domain.

Geometry (G3_anatomical_pennation):
    C = (0, -SLANT)     refined acute corner
    B = (L, 0)
    P3 = (L, H)     second acute corner
    P4 = (0, H - SLANT)

H is each vertical wall's length. The full domain spans y in [-SLANT, H],
giving a longitudinal extent of H + SLANT and a ratio of (H + SLANT) / L.
Both free edges rise by SLANT over width L, parallel to the initial director.

Boundary physical groups:
    actuated : P4 -> C     the moving wall
    fixed    : B -> P3     the fixed wall
    free     : C -> B and P3 -> P4
"""
import math

import gmsh
from mpi4py import MPI
from dolfinx.io import gmshio, XDMFFile

# ---------------------------------------------------------------------------
# Geometry / mesh-size parameters -- tune here
# ---------------------------------------------------------------------------
GEOMETRY_VERSION = "G3_anatomical_pennation"
L = 1.0                     # computational thickness
BELLY_LENGTH_MM = 222.0
FASCICLE_LENGTH_MM = 39.0
REFERENCE_PENNATION_DEG = 30.0
THICKNESS_MM = FASCICLE_LENGTH_MM * math.sin(math.radians(REFERENCE_PENNATION_DEG))
ASPECT_RATIO = BELLY_LENGTH_MM / THICKNESS_MM

# The anatomical reference fixes the aspect ratio. The model angle sets the slants.
PENNATION_DEG = REFERENCE_PENNATION_DEG
PENNATION_RAD = math.radians(PENNATION_DEG)
SLANT = L / math.tan(PENNATION_RAD)
H = ASPECT_RATIO * L - SLANT  # vertical wall length; total extent is H + SLANT

ANATOMICAL_REFERENCE = {
    "belly_length_mm": BELLY_LENGTH_MM,
    "fascicle_length_mm": FASCICLE_LENGTH_MM,
    "pennation_deg": REFERENCE_PENNATION_DEG,
    "thickness_mm": THICKNESS_MM,
}

LC_TIP = L / 60.0           # target element size near the tip
LC_BULK = L / 20.0          # target element size in the bulk
R_REFINE = 0.5 * L          # radius within which element size ~= LC_TIP
R_TRANSITION = 1.0 * L      # radius beyond which element size ~= LC_BULK

# Physical group tags
TAG_ACTUATED = 1
TAG_FIXED = 2
TAG_FREE = 3
TAG_DOMAIN = 100

MESH_FILENAME = "output/mesh.xdmf"


def build_mesh(comm: MPI.Comm = MPI.COMM_WORLD, verbose: bool = False):
    """Build the tagged mesh with the Gmsh Python API and hand it to dolfinx.

    Returns (mesh, cell_tags, facet_tags). facet_tags carries TAG_ACTUATED,
    TAG_FIXED, TAG_FREE on the corresponding boundary facets.
    """
    gmsh.initialize()
    if not verbose:
        gmsh.option.setNumber("General.Terminal", 0)

    if comm.rank == 0:
        gmsh.model.add("muscle_domain")

        C = gmsh.model.geo.addPoint(0.0, -SLANT, 0.0, LC_BULK)
        B = gmsh.model.geo.addPoint(L, 0.0, 0.0, LC_BULK)
        P3 = gmsh.model.geo.addPoint(L, H, 0.0, LC_BULK)
        P4 = gmsh.model.geo.addPoint(0.0, H - SLANT, 0.0, LC_BULK)

        l_hyp = gmsh.model.geo.addLine(C, B)      # free: lower slanted edge
        l_fixed = gmsh.model.geo.addLine(B, P3)   # fixed wall
        l_top = gmsh.model.geo.addLine(P3, P4)    # free: upper slanted edge
        l_act = gmsh.model.geo.addLine(P4, C)     # actuated wall

        loop = gmsh.model.geo.addCurveLoop([l_hyp, l_fixed, l_top, l_act])
        surf = gmsh.model.geo.addPlaneSurface([loop])

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [l_act], TAG_ACTUATED, name="actuated")
        gmsh.model.addPhysicalGroup(1, [l_fixed], TAG_FIXED, name="fixed")
        gmsh.model.addPhysicalGroup(1, [l_hyp, l_top], TAG_FREE, name="free")
        gmsh.model.addPhysicalGroup(2, [surf], TAG_DOMAIN, name="domain")

        # --- local refinement at the tip C: Distance + Threshold fields ---
        dist_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(dist_field, "PointsList", [C])

        thresh_field = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thresh_field, "InField", dist_field)
        gmsh.model.mesh.field.setNumber(thresh_field, "SizeMin", LC_TIP)
        gmsh.model.mesh.field.setNumber(thresh_field, "SizeMax", LC_BULK)
        gmsh.model.mesh.field.setNumber(thresh_field, "DistMin", R_REFINE)
        gmsh.model.mesh.field.setNumber(thresh_field, "DistMax", R_TRANSITION)

        gmsh.model.mesh.field.setAsBackgroundMesh(thresh_field)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

        gmsh.model.mesh.generate(2)

    mesh, cell_tags, facet_tags = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    gmsh.finalize()
    return mesh, cell_tags, facet_tags


def save_mesh(mesh, cell_tags, facet_tags, filename: str = MESH_FILENAME):
    """Save the tagged mesh to XDMF for inspection in ParaView."""
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    with XDMFFile(mesh.comm, filename, "w") as xdmf:
        xdmf.write_mesh(mesh)
        cell_tags.name = "cell_tags"
        facet_tags.name = "facet_tags"
        xdmf.write_meshtags(cell_tags, mesh.geometry)
        xdmf.write_meshtags(facet_tags, mesh.geometry)


if __name__ == "__main__":
    mesh, cell_tags, facet_tags = build_mesh(verbose=True)
    save_mesh(mesh, cell_tags, facet_tags)
    if mesh.comm.rank == 0:
        print(f"Mesh built: {mesh.topology.index_map(2).size_global} cells, "
              f"{mesh.topology.index_map(0).size_global} vertices")
        print(f"Saved to {MESH_FILENAME}")
