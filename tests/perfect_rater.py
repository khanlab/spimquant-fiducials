"""Synthetic placements: the DEFORMABLE mapping of each template definition
(probes: the atlas pia / L4 / WM along the probe line), plus optional noise.
Scoring these should give ~0 error, up to warp inversion error."""
import json, sys, re
import numpy as np, pandas as pd, nibabel as nib
sys.path.insert(0, ".")
from make_protocol import Mapping
P = json.load(open(sys.argv[1])); X = sys.argv[2]; out = sys.argv[3]; noise = float(sys.argv[4]); ses = sys.argv[5]
mp = Mapping(f"{X}/xfm/sub-AS40F2_ses-exvivo_sample-brain_acq-4x_from-subject_to-ABAv3_xfm.nii.gz",
             f"{X}/micr/sub-AS40F2_ses-exvivo_sample-brain_acq-4x_stain-YoPro_level-5_SPIM.nii.gz", 5)
tl = nib.load("data/tpl-ABAv3_seg-all_dseg.nii.gz"); T = np.asarray(tl.dataobj); taff = tl.affine
tsv = pd.read_csv("data/tpl-ABAv3_seg-all_dseg.tsv", sep="\t"); ab = dict(zip(tsv["index"], tsv["abbreviation"]))
LRE = re.compile(r"^(.+?)(1|2/3|4|5|6a|6b)-([LR])$")
lay = {i: LRE.match(s).group(2) for i, s in ab.items() if LRE.match(s)}
def lab(mm):
    v = np.round((np.linalg.inv(taff) @ np.r_[mm, 1])[:3]).astype(int)
    return 0 if np.any(v < 0) or np.any(v >= T.shape) else int(T[tuple(v)])
rng = np.random.default_rng(int(ses))
v0 = mp.vox0_um
rows = []
for l in P["landmarks"]:
    tm = np.array(l["template_mm"])
    pts = {}
    if l["group"] == "probe":
        n = np.array(l["normal_tpl"]); n /= np.linalg.norm(n)
        ts = np.arange(-2500, 2500, 12.5) / 1000
        L = [lay.get(lab(tm + t * n), "") for t in ts]
        k0 = np.argmin(np.abs(ts)); hi = k0; lo = k0
        while hi + 1 < len(ts) and L[hi + 1]: hi += 1
        while lo - 1 >= 0 and L[lo - 1]: lo -= 1
        l4 = [k for k in range(lo, hi + 1) if L[k] == "4"]
        pts["pia"] = tm + ts[hi] * n; pts["WM"] = tm + ts[lo] * n
        if l4: pts["L4"] = tm + ts[int(round(np.mean(l4)))] * n
    else:
        pts["point"] = tm
    for c, q in pts.items():
        p0 = mp.mm_to_l0(mp.deform(q))[0] + rng.normal(size=3) * noise / v0
        rows.append(dict(rater="perfect", session=ses, image=P["image"]["name"], landmark=l["id"], group=l["group"],
                         name=l["name"], click=c, status="placed", x0=p0[0], y0=p0[1], z0=p0[2],
                         x_um=p0[0] * v0[0], y_um=p0[1] * v0[1], z_um=p0[2] * v0[2]))
pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
print(len(rows), "rows")
