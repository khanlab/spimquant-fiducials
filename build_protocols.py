#!/usr/bin/env python
"""Template protocols from the shared ABAv3/YoPro99 candidates, and a merged,
evenly spaced selection across all candidate sets.

1. joint protocols (template space): strong, nucleus-scale, all
2. merged protocol: pool fTRE, generated (3D points and hippocampus) and joint
   candidates; drop the ones judged unusable (EXCLUDE, with reasons); score
   every candidate the same way on BOTH templates (localisation, ambiguity),
   plus agreement between independent sources, a bonus for human-defined
   anatomy and a penalty for large observed errors; group left/right pairs;
   then pick by score with a minimum spacing (Poisson-disk style), the spacing
   chosen to reach about --target landmarks, so dense clusters thin out and no
   small region gets several landmarks.

usage: build_protocols.py --target 45
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from fiducial_candidates import ambiguity, tensor_at
from joint_saliency import block, equalise, tensor
from make_protocol import thumb

TPL = "data/tpl-ABAv3"
YOPRO = "data/yopro99/tpl-ABAv3_stain-YoPro_desc-YoPro99_SPIM.nii.gz"
OUT = Path("protocols/template")

# judged unusable for v1 (see out/compare/README.md and out/joint/README.md)
EXCLUDE = {
    "fTRE:cortex_L_lateral": "surface point, worst observed error",
    "fTRE:cortex_R_lateral": "surface point, worst observed error",
    "fTRE:visualcortex_L_lateral": "surface point",
    "fTRE:visualcortex_R_lateral": "surface point",
    "fTRE:striatum_L_ventrolateral": "no visible feature in SPIM",
    "fTRE:striatum_R_ventrolateral": "no visible feature in SPIM",
    "fTRE:thalamus_L_lateral": "weak in SPIM",
    "fTRE:thalamus_R_lateral": "weak in SPIM",
    "fTRE:LV_dorsolateral": "curve; left only",
    **{f"gen:P{n:02d}": "unnamed blob, not visible in SPIM" for n in (1, 5, 7, 8, 15, 16, 19, 20, 21, 22)},
    **{f"gen:P{n:02d}": "deep cerebellar / cochlear nucleus: not obvious in nuclear stain (recheck at full res)" for n in range(23, 31)},
    **{f"gen:{h}-{s}": "curve along the septotemporal axis" for h in ("Htip-upper", "Htip-lower", "HCA1-CA2") for s in "LR"},
    **{f"joint:{c}": "at the cut edge of YoPro99" for c in ("S068", "S071", "S139", "S140")},
}


def joint_landmark(r, timg, taff):
    nm = str(r.label_name).replace("left ", "").replace("right ", "")
    side = "" if r.hemi == "mid" else f" {r.hemi}"
    return dict(
        id=r.cand, name=f"{nm}{side}", group="point3d", hemi=r.hemi,
        definition=(f"Salient in both ABAv3 and the YoPro99 cohort template ({r.detector}, {r.sigma_um:.0f} um scale), "
                    f"at {r.label_name}; within 200 um: {r.context_200um}. Data-driven: match the thumbnail and "
                    f"click the same point in 3D. Definition to be written."),
        template_mm=[round(float(r.x_mm), 4), round(float(r.y_mm), 4), round(float(r.z_mm), 4)],
        view=dict(kind="ortho"), clicks=["point"], reference_png=thumb(timg, taff, [r.x_mm, r.y_mm, r.z_mm]),
        joint=dict(detector=r.detector, sigma_um=float(r.sigma_um), offset_um=float(r.offset_um)),
    )


def write_protocol(path, pid, lms, note):
    P = dict(protocol=pid, version=2, space="template", template="ABAv3", template_image="tpl-ABAv3_anat.nii.gz",
             note=note, landmarks=lms)
    Path(path).write_text(json.dumps(P))
    print(f"{len(lms):4d} landmarks -> {path}")


def compute_features(df, raw, mask, taff):
    """Localisation (best Foerstner radius over 25/50/100 um) and ambiguity on both templates."""
    A = equalise(raw, mask)
    B = equalise(np.asarray(nib.load(YOPRO).dataobj, np.float32), mask)
    inv = np.linalg.inv(taff)
    ijk = np.round((inv @ np.c_[df[["x_mm", "y_mm", "z_mm"]].to_numpy(), np.ones(len(df))].T)[:3].T).astype(int)
    vox = abs(taff[0, 0]) * 1000
    for nm, X in (("A", A), ("B", B)):
        best = np.full(len(df), np.inf)
        for sig in (25, 50, 100):
            f = 1 if sig <= 50 else 2
            Xf = block(X, f)
            mf = block(mask.astype(np.float32), f) > 0.5
            s = sig / (vox * f)
            C = tensor(Xf, s, 2 * s)
            noise = np.percentile(np.sqrt(C[0, 0] + C[1, 1] + C[2, 2])[mf], 20) ** 2 + 1e-12
            for n, p in enumerate(ijk):
                q = np.clip(np.round((p - (f - 1) / 2) / f).astype(int), 0, np.array(Xf.shape) - 1)
                w = np.linalg.eigvalsh(tensor_at(C, q))
                best[n] = min(best[n], np.sqrt(noise / max(w[0], 1e-12)) * vox * f)
            del C
        df[f"r1_{nm}"] = best
        df[f"amb_{nm}"] = [ambiguity(X, p, 4, 12, 2) for p in ijk]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=45)
    ap.add_argument("--pair-um", type=float, default=400, help="mirror partner tolerance")
    ap.add_argument("--support-um", type=float, default=400, help="independent sources this close agree")
    ap.add_argument("--min-score", type=float, default=-1.0, help="never pick candidates below this")
    ap.add_argument("--unpaired-min-score", type=float, default=0.0, help="lateral points without a mirror partner")
    ap.add_argument("--reuse", action="store_true", help="reuse the features of the last run")
    a = ap.parse_args()

    ti = nib.load(f"{TPL}_anat.nii.gz")
    taff = ti.affine
    raw = np.asarray(ti.dataobj, np.float32)
    lo, hi = np.percentile(raw[raw > 0], [1, 99.5])
    timg = np.clip((raw - lo) / (hi - lo), 0, 1)

    # ---- 1. joint protocols
    allj = pd.read_csv("out/joint/ABAv3_YoPro99.tsv", sep="\t")
    strong = set(pd.read_csv("out/joint/ABAv3_YoPro99_strong.tsv", sep="\t").cand)
    nuclei = set(pd.read_csv("out/joint/ABAv3_YoPro99_nuclei.tsv", sep="\t").cand)
    jl = {r.cand: joint_landmark(r, timg, taff) for r in allj.itertuples()}
    for desc, keep, note in [
        ("jointstrong", strong, "Shared ABAv3/YoPro99 candidates, localised within 50 um in both, offset <= 200 um"),
        ("jointnuclei", nuclei, "Shared ABAv3/YoPro99 candidates picked at nucleus scale (100-200 um)"),
        ("jointall", set(allj.cand), "All 171 shared ABAv3/YoPro99 candidates (joint_saliency.py)"),
    ]:
        write_protocol(OUT / f"tpl-ABAv3_desc-{desc}_landmarks.json", f"{desc}-v0",
                       [jl[c] for c in allj.cand if c in keep], note)

    # ---- 2. pool
    ftre = json.load(open(OUT / "tpl-ABAv3_desc-fTRE_landmarks.json"))["landmarks"]
    gen = [l for l in json.load(open(OUT / "tpl-ABAv3_desc-generated_landmarks.json"))["landmarks"]
           if l["group"] in ("point3d", "hippo")]
    obs = pd.read_csv("out/compare/fTRE_vs_generated.tsv", sep="\t").set_index("id")["observed_median_um"]
    pool = []
    for src, lms in (("fTRE", ftre), ("gen", gen)):
        for l in lms:
            pool.append(dict(key=f"{src}:{l['id']}", source=src, lm=l))
    for r in allj.itertuples():
        pool.append(dict(key=f"joint:{r.cand}", source="joint", lm=jl[r.cand], jrow=r))
    df = pd.DataFrame([dict(key=p["key"], source=p["source"], name=p["lm"]["name"], group=p["lm"]["group"],
                            x_mm=p["lm"]["template_mm"][0], y_mm=p["lm"]["template_mm"][1], z_mm=p["lm"]["template_mm"][2])
                       for p in pool])
    lm_of = {p["key"]: p["lm"] for p in pool}
    df["excluded"] = df.key.map(EXCLUDE).fillna("")
    # joint quality gates (as for 'strong', looser on scale for nuclei)
    jr = allj.set_index("cand")
    for i, r in df[df.source == "joint"].iterrows():
        c = r.key.split(":")[1]
        row = jr.loc[c]
        if df.at[i, "excluded"]:
            continue
        if row.offset_um > 300:
            df.at[i, "excluded"] = "templates disagree (peak offset > 300 um)"
        elif row.dist_saturated_um < 150:
            df.at[i, "excluded"] = "near saturated template voxels"
        elif c not in nuclei and max(row.r1_ABAv3_um, row.r1_YoPro99_um) > 50:
            df.at[i, "excluded"] = "weakly localised in one template"
    print(f"pool {len(df)}, excluded {(df.excluded != '').sum()}")

    # ---- features on both templates, the same for every candidate
    mask = np.asarray(nib.load(f"{TPL}_desc-brain_mask.nii.gz").dataobj) > 0
    cache = OUT / ".merge_features.tsv"
    if a.reuse and cache.exists():
        f0 = pd.read_csv(cache, sep="\t").set_index("key")
        for c in ("r1_A", "r1_B", "amb_A", "amb_B"):
            df[c] = df.key.map(f0[c])
    if not (a.reuse and cache.exists()):
        compute_features(df, raw, mask, taff)
        df[["key", "r1_A", "r1_B", "amb_A", "amb_B"]].to_csv(cache, sep="\t", index=False)
    vox = abs(taff[0, 0]) * 1000
    df["observed_um"] = [obs.get(k.split(":", 1)[1], np.nan) if s == "fTRE" else np.nan for k, s in zip(df.key, df.source)]

    # agreement between independent sources
    P = df[["x_mm", "y_mm", "z_mm"]].to_numpy() * 1000
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    df["support"] = [len({df.source[j] for j in np.where(D[i] <= a.support_um)[0] if df.source[j] != df.source[i]
                          and not df.excluded[j]}) for i in range(len(df))]
    worst_r1 = np.maximum(df.r1_A, df.r1_B)
    df["score"] = (-np.log(worst_r1 / 25)
                   - 2 * np.clip(np.maximum(df.amb_A.fillna(1), df.amb_B.fillna(1)) - 0.7, 0, None)
                   + 0.6 * df.support
                   # human-defined or named anatomy is easier to define for raters
                   + 0.5 * ((df.source == "fTRE") | ((df.source == "gen") & ~df.name.str.match(r"(blob|image) ")))
                   - 1.0 * (df.observed_um > 200).astype(float))

    # left/right units
    df["hemi"] = np.where(df.x_mm.abs() < 0.3, "mid", np.where(df.x_mm < 0, "L", "R"))
    ok = (df.excluded == "") & (df.score >= a.min_score)
    df.loc[(df.excluded == "") & (df.score < a.min_score), "excluded"] = f"score below {a.min_score}"
    units, used = [], set()
    for i in df[ok].sort_values("score", ascending=False).index:
        if i in used:
            continue
        if df.hemi[i] == "mid":
            units.append(([i], df.score[i]))
            used.add(i)
            continue
        mir = P[i] * np.array([-1, 1, 1])
        cand = [j for j in df[ok].index if j not in used and j != i and df.hemi[j] not in ("mid", df.hemi[i])
                and np.linalg.norm(P[j] - mir) <= a.pair_um]
        if cand:
            j = min(cand, key=lambda j: (df.source[j] != df.source[i], np.linalg.norm(P[j] - mir)))
            units.append(([i, j], min(df.score[i], df.score[j])))
            used |= {i, j}
        elif df.score[i] >= a.unpaired_min_score:
            units.append(([i], df.score[i] - 0.5))  # unpaired lateral: lower priority
            used.add(i)
    units.sort(key=lambda u: -u[1])

    def select(rmin_um):
        chosen = []
        for members, _ in units:
            if all(min((np.linalg.norm(P[m] - P[c]) for c in chosen), default=1e9) >= rmin_um for m in members):
                chosen += members
        return chosen

    lo_r, hi_r = 200.0, 4000.0
    for _ in range(25):
        mid = (lo_r + hi_r) / 2
        if len(select(mid)) > a.target:
            lo_r = mid
        else:
            hi_r = mid
    rmin = hi_r
    chosen = select(rmin)
    df["selected"] = df.index.isin(chosen)
    print(f"spacing {rmin:.0f} um -> {len(chosen)} landmarks")

    # report: spacing and coverage, union vs selection
    def nn(idx):
        Q = P[idx]
        d = np.linalg.norm(Q[:, None] - Q[None], axis=2)
        np.fill_diagonal(d, np.inf)
        return d.min(1)
    brain = np.argwhere(mask[::4, ::4, ::4]) * 4
    bmm = (taff @ np.c_[brain, np.ones(len(brain))].T)[:3].T * 1000
    def coverage(idx, r=1500):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(P[idx]).query(bmm)
        return (d <= r).mean(), np.median(d), np.percentile(d, 95)
    allok = df.index[ok].to_numpy()
    for nm, idx in (("all usable", allok), ("selected", np.array(chosen))):
        c, med, p95 = coverage(idx)
        d = nn(idx)
        print(f"{nm:11s} n={len(idx):3d}  nearest-neighbour spacing median {np.median(d):.0f} um (min {d.min():.0f}); "
              f"brain within 1.5 mm of a landmark {100 * c:.0f} %, distance to nearest landmark median {med:.0f}, 95 % {p95:.0f} um")

    df.drop(columns=[]).to_csv(OUT / "tpl-ABAv3_desc-merged_selection.tsv", sep="\t", index=False, float_format="%.3g")
    # merged protocol: landmarks as in their source protocol, ids prefixed by source
    lms = []
    pref = {"fTRE": "F", "gen": "G", "joint": "J"}
    for i in sorted(chosen, key=lambda i: (df.hemi[i] != "mid", -df.y_mm[i], df.x_mm[i])):
        l = dict(lm_of[df.key[i]])
        l["id"] = f"{pref[df.source[i]]}-{l['id']}"
        l["source"] = df.key[i]
        l["merge_score"] = round(float(df.score[i]), 3)
        lms.append(l)
    write_protocol(OUT / "tpl-ABAv3_desc-merged_landmarks.json", "merged-v0", lms,
                   f"Evenly spaced selection (min spacing {rmin:.0f} um) from fTRE, generated (3D points, hippocampus) "
                   f"and shared ABAv3/YoPro99 candidates; see tpl-ABAv3_desc-merged_selection.tsv")


if __name__ == "__main__":
    main()
