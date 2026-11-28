#!/usr/bin/env python
"""Import 3D Slicer markups (mrk.json) into the landmark formats used here.

  template  markups in template space -> a TEMPLATE PROTOCOL (landmark set):
            template RAS mm, names, definitions, thumbnails. One markups file
            per landmark or one file with many points; names from the point
            labels, or from the file names with --names-from-files.
  subject   markups placed on one subject image -> a DERIVATIVES record:
            *_landmarks.tsv (the landmark page's columns) + .json sidecar +
            .fcsv + .mrk.json, coordinates as voxel indices of the image:
            - micr: level-0 voxel index of the full-resolution image, from
              points placed on a level-L downsample (--ref-nifti, --level):
              i0 = 2^L * v + (2^L - 1) / 2, as pyramids halve with floor(n/2)
            - anat: voxel index of the NIfTI itself (BIDS convention)

Markups positions are read in the coordinate system the file declares (LPS
or RAS); points whose positionStatus is not "defined" become "absent".
Names are normalised: a "Template_" / "Template_SPIM_" prefix and a trailing
"-<n>" (Slicer's counter) are dropped.
"""
import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np

PREFIX = re.compile(r"^(Template_SPIM_|Template_|SPIM_|MRI_)")
SUFFIX = re.compile(r"-\d+$")


def norm_name(s):
    return SUFFIX.sub("", PREFIX.sub("", s.strip()))


def read_markups(path):
    """[(label, ras_mm or None, status)] from a Slicer markups JSON."""
    d = json.loads(Path(path).read_text())
    out = []
    for mk in d.get("markups", []):
        cs = mk.get("coordinateSystem", "LPS").upper()
        units = mk.get("coordinateUnits", "mm")
        if units != "mm":
            raise ValueError(f"{path}: coordinateUnits {units}, expected mm")
        for cp in mk.get("controlPoints", []):
            st = cp.get("positionStatus", "defined")
            pos = cp.get("position")
            if st != "defined" or pos is None:
                out.append((cp.get("label", ""), None, "absent"))
                continue
            p = np.array(pos, float)
            if cs == "LPS":
                p = p * np.array([-1, -1, 1])
            elif cs != "RAS":
                raise ValueError(f"{path}: coordinateSystem {cs}")
            out.append((cp.get("label", ""), p, "placed"))
    return out


def write_fcsv(path, names, ras):
    """Slicer fcsv (RAS), as used by the AFIDs project."""
    with open(path, "w") as f:
        f.write("# Markups fiducial file version = 4.10\n# CoordinateSystem = 0\n"
                "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n")
        for i, (n, p) in enumerate(zip(names, ras)):
            if p is None:
                continue
            f.write(f"vtkMRMLMarkupsFiducialNode_{i + 1},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f},"
                    f"0,0,0,1,1,1,1,{n},,\n")


def write_mrk(path, names, ras):
    """Slicer markups JSON (RAS), one point per landmark, labels = names."""
    cps = [{"id": str(i + 1), "label": n, "position": [float(x) for x in p], "positionStatus": "defined"}
           for i, (n, p) in enumerate(zip(names, ras)) if p is not None]
    d = {"@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/"
                    "Resources/Schema/markups-schema-v1.0.3.json#",
         "markups": [{"type": "Fiducial", "coordinateSystem": "RAS", "coordinateUnits": "mm",
                      "controlPoints": cps}]}
    Path(path).write_text(json.dumps(d, indent=1))


# ---- template ------------------------------------------------------------------

def cmd_template(a):
    files = sorted(Path(a.input).glob("*.json")) if Path(a.input).is_dir() else [Path(a.input)]
    names, ras = [], []
    for f in files:
        pts = read_markups(f)
        for lab, p, st in pts:
            if a.names_from_files and len(pts) == 1:
                n = norm_name(f.name.replace(".mrk.json", "").replace(".json", ""))
            else:
                n = norm_name(lab)
            if p is None:
                print(f"  {f.name}: {lab} undefined, skipped")
                continue
            names.append(n)
            ras.append(p)
            if norm_name(lab) != n:
                print(f"  {f.name}: label '{lab}' -> name '{n}' (from the file name)")
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate names: {sorted(n for n in names if names.count(n) > 1)}")

    from make_protocol import thumb  # same thumbnails as generated protocols
    ti = nib.load(a.tpl_anat)
    timg = np.asarray(ti.dataobj, np.float32)
    lo, hi = np.percentile(timg[timg > 0], [1, 99.5])
    timg = np.clip((timg - lo) / (hi - lo), 0, 1)
    vox = np.array([(np.linalg.inv(ti.affine) @ np.r_[p, 1])[:3] for p in ras])
    inside = ((vox >= 0) & (vox < np.array(timg.shape))).all(1)
    if not inside.all():
        raise SystemExit(f"points outside the template image: {[n for n, k in zip(names, inside) if not k]}")
    defs = json.loads(Path(a.definitions).read_text()) if a.definitions else {}
    lms = []
    for n, p in zip(names, ras):
        hemi = "L" if re.search(r"(^|_)L(_|$)|^LH|^LV", n) else "R" if re.search(r"(^|_)R(_|$)|^RH|^RV", n) else ""
        lms.append(dict(id=n, name=n.replace("_", " "), group="point3d", hemi=hemi,
                        definition=defs.get(n, f"{n.replace('_', ' ')} (imported from 3D Slicer; "
                                               "definition to be written). Match the template thumbnail."),
                        template_mm=[round(float(x), 4) for x in p], view=dict(kind="ortho"),
                        clicks=["point"], reference_png=thumb(timg, ti.affine, p)))
    proto = dict(protocol=a.id, version=2, space="template", template=a.template,
                 template_image=Path(a.tpl_anat).name,
                 source=dict(kind="3D Slicer markups", path=str(a.input)), landmarks=lms)
    out = Path(a.out)
    out.write_text(json.dumps(proto))
    write_fcsv(out.with_suffix(".fcsv"), names, ras)
    write_mrk(out.with_suffix(".mrk.json"), names, ras)
    print(f"{len(lms)} landmarks -> {out} (+ .fcsv, .mrk.json)")


# ---- subject ---------------------------------------------------------------------

COLUMNS = ["rater", "session", "image", "landmark", "group", "name", "click", "status",
           "x0", "y0", "z0", "x_um", "y_um", "z_um", "seconds", "fov_um", "depth_um", "tilt_deg",
           "updated", "note"]


def cmd_subject(a):
    ref = nib.load(a.ref_nifti)
    A = ref.affine
    pts = read_markups(a.markups)
    proto_ids = None
    if a.protocol:
        proto_ids = {l["id"] for l in json.loads(Path(a.protocol).read_text())["landmarks"]}
    f = 2 ** a.level if a.modality == "micr" else 1
    vox0 = np.abs(np.diag(A)[:3]) * 1000 / f  # um, x y z (level-0 voxel)
    rows, names, ras, unmatched = [], [], [], []
    shape = np.array(ref.shape[:3])
    for lab, p, st in pts:
        n = norm_name(lab)
        if proto_ids is not None and n not in proto_ids:
            unmatched.append(n)
        i0 = None
        if p is not None:
            v = (np.linalg.inv(A) @ np.r_[p, 1])[:3]
            if np.any(v < -0.5) or np.any(v > shape - 0.5):
                print(f"  warning: {n} outside the reference image (voxel {v.round(1)})")
            i0 = v * f + (f - 1) / 2
        rows.append(dict(rater=a.rater, session=a.session, image=a.image_name, landmark=n, group="point3d",
                         name=n.replace("_", " "), click="point" if i0 is not None else "", status=st,
                         x0="" if i0 is None else f"{i0[0]:.2f}", y0="" if i0 is None else f"{i0[1]:.2f}",
                         z0="" if i0 is None else f"{i0[2]:.2f}",
                         x_um="" if i0 is None else f"{i0[0] * vox0[0]:.2f}",
                         y_um="" if i0 is None else f"{i0[1] * vox0[1]:.2f}",
                         z_um="" if i0 is None else f"{i0[2] * vox0[2]:.2f}",
                         seconds="", fov_um="", depth_um="", tilt_deg="", updated="",
                         note=f"imported from {Path(a.markups).name} (label '{lab}')"))
        names.append(n)
        ras.append(p)
    out = Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_landmarks.tsv", "w") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in COLUMNS) + "\n")
    side = dict(
        Description="Manual anatomical landmarks, imported from 3D Slicer markups.",
        Sources=[a.image_name],
        Protocol=a.protocol_id,
        Rater=a.rater, Session=a.session,
        CoordinateSpace=("level-0 voxel index (x, y, z) of the image; x is the fastest array axis; "
                         "integers are voxel centres" if a.modality == "micr" else
                         "voxel index (i, j, k) of the image, first voxel 0 (BIDS convention)"),
        VoxelSize0_um_xyz=[round(float(x), 4) for x in vox0],
        PlacedOn=dict(image=Path(a.ref_nifti).name, level=a.level if a.modality == "micr" else 0,
                      voxel_size_um=[round(float(x), 2) for x in np.abs(np.diag(A)[:3]) * 1000],
                      tool="3D Slicer", markups=str(a.markups),
                      note="placement resolution is that of the image placed on, not level 0"),
    )
    Path(f"{out}_landmarks.json").write_text(json.dumps(side, indent=1))
    write_fcsv(f"{out}_landmarks.fcsv", names, ras)  # world RAS of the reference image
    write_mrk(f"{out}_landmarks.mrk.json", names, ras)
    msg = f"{sum(r['status'] == 'placed' for r in rows)} placed, {sum(r['status'] != 'placed' for r in rows)} absent"
    if unmatched:
        msg += f"; not in the protocol: {unmatched}"
    print(f"{out}_landmarks.tsv: {msg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("template", help="template-space markups -> template protocol")
    t.add_argument("input", help="markups file or folder of them")
    t.add_argument("--tpl-anat", required=True)
    t.add_argument("--template", default="ABAv3")
    t.add_argument("--id", required=True, help="protocol / landmark-set id")
    t.add_argument("--names-from-files", action="store_true")
    t.add_argument("--definitions", help="json {name: definition}")
    t.add_argument("--out", required=True)
    s = sp.add_parser("subject", help="subject markups -> derivatives record")
    s.add_argument("markups")
    s.add_argument("--ref-nifti", required=True, help="the image the points were placed on")
    s.add_argument("--modality", choices=["micr", "anat"], required=True)
    s.add_argument("--level", type=int, default=5, help="micr: pyramid level of --ref-nifti")
    s.add_argument("--image-name", required=True, help="the full-resolution image the indices refer to")
    s.add_argument("--rater", required=True)
    s.add_argument("--session", default="1")
    s.add_argument("--protocol", help="template protocol, to check names")
    s.add_argument("--protocol-id", default="")
    s.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    {"template": cmd_template, "subject": cmd_subject}[a.cmd](a)


if __name__ == "__main__":
    main()
