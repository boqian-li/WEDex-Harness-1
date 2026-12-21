"""Convert the two pinned Wuji STEP solids from millimetres to binary STL in metres."""
from pathlib import Path

import numpy as np

PARTS = (
    ("hand/attachment/step/Direct-Adapter-Mount.step", "wuji_direct_adapter.stl",
     (-30., -26., 0., 30., 26., 30.)),
    ("hand2/body/step/Wuji-Hand2-Adapter-Mount-Beta1.step", "Wuji-Hand2-Adapter-Mount-Beta1.step.stl",
     (22.4267, -32.1131, -54.478, 82.3887, 27.8487, -46.478)),
)


def convert(hands: Path, output: Path):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    output.mkdir()
    for source, filename, bounds in PARTS:
        reader = STEPControl_Reader()
        if reader.ReadFile(str(hands / source)) != IFSelect_RetDone or not reader.TransferRoots():
            raise ValueError(f"Cannot read {source}")
        # The Beta 1 file also contains four other solids. Select only the flange plate.
        solids = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
        matches = []
        while solids.More():
            box = Bnd_Box()
            BRepBndLib.AddOptimal_s(solids.Current(), box, False, False)
            limits = box.CornerMin().Coord() + box.CornerMax().Coord()
            if np.allclose(limits, bounds, atol=.001, rtol=0):
                matches.append(solids.Current())
            solids.Next()
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one matching solid in {source}")
        solid = matches[0]
        path = output / filename
        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        mesh = BRepMesh_IncrementalMesh(solid, .01, False, .15, False)
        if not mesh.IsDone() or not writer.Write(solid, str(path)):
            raise ValueError(f"Cannot mesh {source}")
        data = bytearray(path.read_bytes())
        data[:80] = b"WEDex adapter in metres".ljust(80)
        triangles = np.frombuffer(data, dtype=[("normal", "<f4", (3,)), ("xyz", "<f4", (3,3)),
                                               ("attr", "<u2")], offset=84)
        xyz = triangles["xyz"]
        if not np.isfinite(xyz).all() or len(xyz) != int.from_bytes(data[80:84], "little"):
            raise ValueError(f"Invalid mesh for {source}")
        xyz /= 1000
        path.write_bytes(data)
