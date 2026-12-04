#!/usr/bin/env python
"""Convert the older Slicer landmark derivatives (manual_landmarks) into datasets for
SPIMquant --landmarks_dir: placements per scan (micr/, and the ki3 MRI in anat/), and the
fTRE template protocol. Writes derivatives/landmarks_fTRE-v1 of each dataset; refuses to
write into an existing folder.

    python build_landmark_datasets.py [--out-root DIR]   # DIR: write there instead (a test)
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
NAME = "landmarks_fTRE-v1"
PROTO = HERE / "protocols/template/tpl-ABAv3_desc-fTRE_landmarks.json"
K = Path("/nfs/trident3/lightsheet/prado/mouse_app_lecanemab_ki3_aggregated")
M = Path("/nfs/trident3/lightsheet/prado/mouse_app_mapt_apoe/trident_rescans")
MRI = Path("/nfs/trident3/mri/prado/ki3")
KI3 = "AS134F1 AS134F3 AS135M5 AS135M6 AS135M7 AS135M8".split()


def one(globbed, what):
    f = sorted(globbed)
    if not f:
        raise SystemExit(f"no {what}")
    return f[0]


def jobs():
    for s in KI3:
        st = f"sub-{s}_ses-exvivo_sample-brain_acq-4x"
        d = f"sub-{s}/ses-exvivo/micr"
        yield K, "micr", K / f"derivatives/manual_landmarks/{d}/{st}_from-SPIM_landmarks.json", one([p for p in (K / f"derivatives/spimquant-v0.9.0/{d}").glob(f"{st}_stain-*_level-5_SPIM.nii.gz") if "space-" not in p.name], f"ref {s}"), K / f"bids/{d}/{st}_SPIM.ims", f"{d}/{st}"
    for s in "o21 o24 o25 o27".split():
        st = f"sub-{s}_sample-brain_acq-blaze"
        d = f"sub-{s}/micr"
        refs = [p for p in (M / f"derivatives/spimquant-v0.9.1_lantern_mapt/{d}").glob(f"{st}_stain-*_level-5_SPIM.nii.gz") if "space-" not in p.name]
        yield M, "micr", M / f"derivatives/manual_landmarks/{d}/{st}_from-SPIM_landmarks.json", one(refs, f"ref {s}"), M / f"bids/{d}/{st}_SPIM.ims", f"{d}/{st}"
    for s in KI3:  # MRI of the same animals, in the ki3 lightsheet dataset
        st = f"sub-{s}_ses-11m_acq-GRE"
        d = f"sub-{s}/ses-11m/anat"
        ref = MRI / f"bids/{d}/{st}_rec-avgecho_run-1_T2starw.nii.gz"
        yield K, "anat", MRI / f"derivatives/manual_landmarks/{d}/{st}_from-T2starw_landmarks.json", ref, ref, f"{d}/{st}"


ap = argparse.ArgumentParser()
ap.add_argument("--out-root", type=Path)
a = ap.parse_args()
pid = json.loads(PROTO.read_text())["protocol"]
out = {R: (a.out_root / R.name if a.out_root else R / "derivatives") / NAME for R in (K, M)}
for o in out.values():
    if o.exists():
        raise SystemExit(f"{o} exists")
todo = list(jobs())
for _, _, mk, ref, img, _ in todo:
    for p in (mk, ref):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    if not img.is_symlink() and not img.exists():
        raise SystemExit(f"missing {img}")
for R, mod, mk, ref, img, stem in todo:
    prefix = out[R] / f"{stem}_desc-ideol3"
    subprocess.run([sys.executable, HERE / "import_markups.py", "subject", mk, "--ref-nifti", ref, "--modality", mod, "--level", "5",
                    "--image-name", img.name, "--rater", "ideol3", "--protocol", PROTO, "--protocol-id", pid, "--out-prefix", prefix], check=True)
    side = Path(f"{prefix}_landmarks.json")
    j = json.loads(side.read_text())
    j["Template"] = "ABAv3"
    j["PlacedOn"]["reference_path"] = str(ref)
    j["PlacedOn"]["slicer_frame"] = "the .fcsv and .mrk.json are RAS mm in the world of the reference image"
    if mod == "anat":
        j["SourceImagePath"] = str(img)
        j["PlacedOn"]["note"] = "all ses-11m acq-GRE runs and echoes share this grid"
    if R is M:
        j["PlacedOn"]["note"] = ("placed on SPIMquant v0.1.1-alpha PI level-5 images, then moved by rigid alignment onto the Imaris "
                                 "level-5 grid (see manual_landmarks); the index resolution is that of level 5")
    side.write_text(json.dumps(j, indent=1))
for R, o in out.items():
    (o / "tpl-ABAv3").mkdir(parents=True)
    shutil.copy(PROTO, o / "tpl-ABAv3" / PROTO.name)
    src = [{"URL": "../manual_landmarks"}, {"URL": "../../bids"}]
    if R is K:
        src += [{"URL": f"file://{MRI}/derivatives/manual_landmarks"}, {"URL": f"file://{MRI}/bids"}]
    (o / "dataset_description.json").write_text(json.dumps({
        "Name": "Manual anatomical landmarks (fTRE, 27 points), for SPIMquant --landmarks_dir", "BIDSVersion": "1.9.0", "DatasetType": "derivative", "DatasetVersion": "1",
        "GeneratedBy": [{"Name": "spimquant-fiducials build_landmark_datasets.py", "Description":
            "Converted from 3D Slicer markups (manual_landmarks) to voxel indices: micr/ = level-0 index of the raw scan (x fastest, integers at "
            "voxel centres); anat/ = voxel index of the NIfTI. Landmarks a brain lacks have no row."}], "SourceDatasets": src}, indent=1))
