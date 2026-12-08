"""Re-simulate the test cases at a higher output resolution (e.g. 256 x 256).

The dataset only exists at 128 x 128. To test the models on a finer grid I need real
ground truth, so I re-run the CFD for the test cases with the generator from
Deep-Flow-Prediction (github.com/thunil/Deep-Flow-Prediction, data/dataGen.py):
same airfoil, same free stream, same mesh template, same solver settings (simpleFoam,
Spalart-Allmaras, 500 iterations). The only change is the sampling grid.

The free stream is read from the 128 file (channels 0, 1), the airfoil from its name,
e.g. e221_1045_-35.npz -> e221.dat.

The grid points are x = (i/res - 0.5)*2 + 0.5, y = (j/res - 0.5)*2, like dataGen.py,
so for res=256 every second point is exactly a point of the 128 grid. That gives a
check: the 256 result subsampled [::2, ::2] should match the official 128 file.

Runs inside WSL (Ubuntu 22.04, OpenFOAM v2112, gmsh 4.8):
    python3 gen_test.py --src128 <test folder> --dfp /root/runs/dfp/data --out <dir>
"""
import argparse
import glob
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

FOAM = "source /usr/lib/openfoam/openfoam2112/etc/bashrc >/dev/null 2>&1; "


def sh(cmd, cwd):
    return subprocess.run(["bash", "-c", FOAM + cmd], cwd=cwd,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def grid(res):
    """Points in the same order as dataGen.py loops over them (y outer, x inner)."""
    pts = []
    for y in range(res):
        for x in range(res):
            pts.append(((x / res - 0.5) * 2 + 0.5, (y / res - 0.5) * 2))
    return pts


def write_cloud(case, res):
    with open(os.path.join(case, "system/internalCloud"), "w") as f:
        f.write("FoamFile { version 2.0; format ascii; class dictionary; object internalCloud; }\n")
        f.write("type sets;\nlibs (\"libsampling.so\");\nexecuteControl writeTime;\n"
                "writeControl writeTime;\ninterpolationScheme cellPoint;\nsetFormat raw;\n"
                "fields (p U);\nsets\n(\n    cloud\n    {\n        type cloud;\n        axis xyz;\n"
                "        points\n        (\n")
        for x, y in grid(res):
            f.write(f"            ({x!r} {y!r} 0.5)\n")
        f.write("        );\n    }\n);\n")


def gen_mesh(case, airfoil_file):
    """Same as genMesh() in dataGen.py, plus -format msh2 for the newer gmsh."""
    ar = np.loadtxt(airfoil_file, skiprows=1)
    if np.max(np.abs(ar[0] - ar[-1])) < 1e-6:
        ar = ar[:-1]
    out = ""
    idx = 1000
    for n in range(ar.shape[0]):
        out += "Point({}) = {{ {}, {}, 0.00000000, 0.005}};\n".format(idx, ar[n][0], ar[n][1])
        idx += 1
    with open(os.path.join(case, "airfoil_template.geo")) as f:
        geo = f.read().replace("POINTS", out).replace("LAST_POINT_INDEX", str(idx - 1))
    with open(os.path.join(case, "airfoil.geo"), "w") as f:
        f.write(geo)
    if sh("gmsh airfoil.geo -3 -format msh2 -o airfoil.msh", case) != 0:
        return False
    if sh("gmshToFoam airfoil.msh", case) != 0:
        return False
    path = os.path.join(case, "constant/polyMesh/boundary")
    lines, in_block, in_aero = [], False, False
    for line in open(path):
        if "front" in line or "back" in line:
            in_block = True
        elif "aerofoil" in line:
            in_aero = True
        if in_block and "type" in line:
            line = line.replace("patch", "empty")
            in_block = False
        if in_aero and "type" in line:
            line = line.replace("patch", "wall")
            in_aero = False
        lines.append(line)
    open(path, "w").writelines(lines)
    return True


def read_cloud(case, res):
    """Return {(i, j): (p, ux, uy)} on the res x res grid. OpenFOAM writes the point
    coordinates with 6 significant digits, so I match them to the nearest grid index.
    Points inside the airfoil are not written at all."""
    d = os.path.join(case, "postProcessing/internalCloud/500")
    p = np.loadtxt(glob.glob(os.path.join(d, "cloud_p.xy"))[0])
    u = np.loadtxt(glob.glob(os.path.join(d, "cloud_U.xy"))[0])
    def idx(r):
        return (int(round(((r[0] - 0.5) / 2 + 0.5) * res)), int(round((r[1] / 2 + 0.5) * res)))
    pd = {idx(r): r[3] for r in p}
    return {idx(r): (pd[idx(r)], r[3], r[4]) for r in u}


def run_case(args):
    f128, dfp, out_dir, work, res = args
    name = os.path.splitext(os.path.basename(f128))[0]
    target = os.path.join(out_dir, name + ".npz")
    if os.path.exists(target):
        return name, "exists"
    airfoil = name.rsplit("_", 2)[0]
    a128 = np.load(f128)["a"]
    fluid = a128[2] < 0.5
    fsx, fsy = float(a128[0][fluid][0]), float(a128[1][fluid][0])

    case = os.path.join(work, name)
    shutil.rmtree(case, ignore_errors=True)
    shutil.copytree(os.path.join(dfp, "OpenFOAM"), case)
    os.makedirs(os.path.join(case, "constant/polyMesh/sets"), exist_ok=True)
    # OpenFOAM v2112 needs an explicit freestreamValue for freestreamPressure (v5 did not)
    pf = os.path.join(case, "0/p")
    txt = open(pf).read().replace("type            freestreamPressure;",
                                  "type            freestreamPressure;\n        freestreamValue uniform 0;")
    open(pf, "w").write(txt)
    write_cloud(case, res)
    if not gen_mesh(case, os.path.join(dfp, "coord_seligFmt", airfoil + ".dat")):
        return name, "mesh failed"
    with open(os.path.join(case, "U_template")) as fi, open(os.path.join(case, "0/U"), "w") as fo:
        fo.write(fi.read().replace("VEL_X", str(fsx)).replace("VEL_Y", str(fsy)))
    sh("./Allclean && simpleFoam > foam.log 2>&1", case)
    try:
        vals = read_cloud(case, res)
    except Exception as e:                      # noqa: BLE001
        return name, f"no output ({e})"

    out = np.zeros((6, res, res), dtype=np.float32)
    for y in range(res):
        for x in range(res):
            key = (x, y)
            if key in vals:
                out[0, x, y], out[1, x, y] = fsx, fsy
                out[3:, x, y] = vals[key]
            else:
                out[2, x, y] = 1.0
    np.savez_compressed(target, a=out)
    if not os.environ.get("KEEP_CASE"):
        shutil.rmtree(case, ignore_errors=True)
    return name, "ok"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src128", required=True)
    p.add_argument("--dfp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", default="/root/runs/dfp_cases")
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", type=int, default=0, help="run only the first N cases")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src128, "*.npz")))
    if a.only:
        files = files[:a.only]
    jobs = [(f, a.dfp, a.out, a.work, a.res) for f in files]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, status in ex.map(run_case, jobs):
            print(name, status, flush=True)
