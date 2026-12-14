"""P6 step 1: re-run the P4 build physics (no render) and dump everything Blender needs.

Out: results/p6/scene.json  static: geoms (body, type, size, local pos/quat, rgba, mesh/texture refs), cables,
                            desk (hfield + top_fill.jpg mapping), per-frame flags meta
     results/p6/anim.npz    per frame: body xpos (F,nb,3), xquat (F,nb,4 wxyz), cable points per cable (F,n,3),
                            fast flag, powered, dist_cm (nan = no reading)
     results/p6/meshes.npz  mesh vertices/faces/texcoords in MuJoCo's mesh frame (geom pos/quat apply on top)

  ./scripts/guarded.sh scripts/p6_export.py        # ~same physics as p4_build.py --norender
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4_build as P  # noqa: E402
import twin as T  # noqa: E402

OUT = P.RES / "p6"
# top_fill.jpg mapping (clean3d.py: DESK polygon + 1 cm margin, --mm 0.5; image x = desk x, image y = -desk y)
DESK = [(0.207, 0.251), (0.467, -0.213), (-0.60, -0.748), (-0.60, -0.153)]
MPP = 0.0005


class Rec(P.Builder):
    rec = None

    def frame(self):
        st = super().frame()
        if self.rec is not None:
            d = self.d
            self.rec["xpos"].append(d.xpos.astype(np.float32).copy())
            self.rec["xquat"].append(d.xquat.astype(np.float32).copy())
            for c, ids in self.cab_ids.items():
                pts = d.xpos[ids].copy()
                g = self.cab_last_geom[c]   # far end of the last capsule = body pos + R (2 * geom local pos)
                pts = np.vstack([pts, d.xpos[ids[-1]] + d.xmat[ids[-1]].reshape(3, 3) @ (2 * self.m.geom_pos[g])])
                self.rec["cab"][c].append(pts.astype(np.float32))
            self.rec["fast"].append(bool(self.fast))
            self.rec["powered"].append(bool(st["powered"]))
            self.rec["dist"].append(np.nan if st["dist_cm"] is None else float(st["dist_cm"]))
        return st


def cables(m):
    out = {}
    names = [m.body(i).name for i in range(m.nbody)]
    for pre in sorted({n.split("_cB")[0] for n in names if "_cB" in n}):
        ids = [i for i, n in enumerate(names) if n.startswith(f"{pre}_cB")]
        out[pre] = ids
    return out


def static(m, cab_ids):
    geoms, cab_geoms = [], set()
    for ids in cab_ids.values():
        cab_geoms |= {g for g in range(m.ngeom) if m.geom_bodyid[g] in ids}
    for g in range(m.ngeom):
        if g in cab_geoms:
            continue
        mid = int(m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
        mat = int(m.geom_matid[g])
        tex = None
        if mat >= 0:
            t = int(m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB])
            tex = m.tex(t).name if t >= 0 else None
        geoms.append(dict(name=m.geom(g).name, body=int(m.geom_bodyid[g]), bname=m.body(int(m.geom_bodyid[g])).name,
                          type=int(m.geom_type[g]), size=m.geom_size[g].tolist(), pos=m.geom_pos[g].tolist(),
                          quat=m.geom_quat[g].tolist(), rgba=(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist(),
                          group=int(m.geom_group[g]), contype=int(m.geom_contype[g]), conaff=int(m.geom_conaffinity[g]),
                          mesh=m.mesh(mid).name if mid >= 0 else None, tex=tex))
    cabs = {}
    for c, ids in cab_ids.items():
        g = [k for k in range(m.ngeom) if m.geom_bodyid[k] == ids[0]][0]
        cabs[c] = dict(n=len(ids) + 1, r=float(m.geom_size[g, 0]), rgba=m.geom_rgba[g].tolist())
    hf = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD][0]
    h = int(m.geom_dataid[hf])
    x0, x1 = min(p[0] for p in DESK) - 0.01, max(p[0] for p in DESK) + 0.01
    y0, y1 = min(p[1] for p in DESK) - 0.01, max(p[1] for p in DESK) + 0.01
    desk = dict(pos=m.geom_pos[hf].tolist(), size=m.hfield_size[h].tolist(), nrow=int(m.hfield_nrow[h]),
                ncol=int(m.hfield_ncol[h]), tex="out/splat/clean3d/top_fill.jpg", tex_x0=x0, tex_y1=y1, tex_mpp=MPP,
                tex_wh=[int(round((x1 - x0) / MPP)), int(round((y1 - y0) / MPP))])
    texs = {m.tex(t).name: dict(w=int(m.tex_width[t]), h=int(m.tex_height[t]), nc=int(m.tex_nchannel[t]))
            for t in range(m.ntex)}
    return dict(geoms=geoms, cables=cabs, desk=desk, textures=texs, fps=P.FPS,
                bodies=[m.body(i).name for i in range(m.nbody)])


def meshes(m, used, hf_geom):
    arr = {}
    for nm in used:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, nm)
        va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
        fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        arr[f"{nm}__v"] = m.mesh_vert[va:va + vn]
        arr[f"{nm}__f"] = m.mesh_face[fa:fa + fn]
        if m.mesh_texcoordnum[i] > 0:
            ta, tn = m.mesh_texcoordadr[i], m.mesh_texcoordnum[i]
            arr[f"{nm}__uv"] = m.mesh_texcoord[ta:ta + tn]
            arr[f"{nm}__fuv"] = m.mesh_facetexcoord[fa:fa + fn]
    h = int(m.geom_dataid[hf_geom])
    a = m.hfield_adr[h]
    arr["desk__h"] = m.hfield_data[a:a + m.hfield_nrow[h] * m.hfield_ncol[h]].reshape(m.hfield_nrow[h], m.hfield_ncol[h])
    for t in range(m.ntex):   # texture pixels (MuJoCo stores rows top->bottom as loaded)
        ad, w, hh, nc = m.tex_adr[t], m.tex_width[t], m.tex_height[t], m.tex_nchannel[t]
        arr[f"tex__{m.tex(t).name}"] = m.tex_data[ad:ad + w * hh * nc].reshape(hh, w, nc)
    return arr


def main():
    import argparse
    a = argparse.Namespace(norender=True, w=960, h=540, short=False, fovy=32.0, only="", fdir="", top=False,
                           maxframes=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    b = Rec(a, Rec(a).cable_pass())
    m = b.m
    b.cab_ids = cables(m)
    b.cab_last_geom = {c: [g for g in range(m.ngeom) if m.geom_bodyid[g] == ids[-1]][0] for c, ids in b.cab_ids.items()}
    b.rec = dict(xpos=[], xquat=[], fast=[], powered=[], dist=[], cab={c: [] for c in b.cab_ids})
    OUT.mkdir(parents=True, exist_ok=True)
    st = static(m, b.cab_ids)
    hf = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD][0]
    np.savez_compressed(OUT / "meshes.npz", **meshes(m, sorted({g["mesh"] for g in st["geoms"] if g["mesh"]}), hf))
    (OUT / "scene.json").write_text(json.dumps(st, indent=1))
    print("cables:", {c: len(i) for c, i in b.cab_ids.items()}, "geoms:", len(st["geoms"]), "bodies:", m.nbody, flush=True)
    try:
        b.run()
    finally:
        r = b.rec
        np.savez_compressed(OUT / "anim.npz", xpos=np.array(r["xpos"]), xquat=np.array(r["xquat"]),
                            fast=np.array(r["fast"]), powered=np.array(r["powered"]), dist=np.array(r["dist"]),
                            **{f"cab__{c}": np.array(v) for c, v in r["cab"].items()})
        print(f"wrote results/p6/anim.npz: {len(r['xpos'])} frames", flush=True)


if __name__ == "__main__":
    main()
