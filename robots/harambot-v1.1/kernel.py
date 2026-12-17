"""The geometry kernel the CAD code imports: plain OpenCascade through occ.py (`uv run python ...` in this folder).

    from kernel import Part, MeshPart, Matrix, Vector

MICO_KERNEL=freecad (under freecadcmd) selects FreeCAD's own Part instead: only checks/compare_kernels.py uses it,
to show the two kernels build the same robot.
"""
import os

if os.environ.get("MICO_KERNEL") == "freecad":
    import Part  # noqa: F401
    from FreeCAD import Matrix, Vector  # noqa: F401

    try:
        import MeshPart  # noqa: F401
    except ImportError:
        MeshPart = None
    NAME = "freecad"
else:
    from occ import MeshPart, Matrix, Part, Vector  # noqa: F401

    NAME = "occ"
