"""Stage 1, part 2: model output against labels, and native-resolution 1:1 crops."""

import numpy as np
from skimage import measure

from solarsight.analysis.diagnostics import load_run
from solarsight.art import review, tone
from solarsight.art.sources import SolarArchive, probability_maps
from solarsight.art.studio import Studio

archive = SolarArchive()
studio = Studio("letter-study", source_root="art/_studies", output_root="outputs/art/_studies")

with studio.run("immerse-model", params={"run": "runs/unet_7ch_scratch"}) as run:
    model = load_run("runs/unet_7ch_scratch", device="cuda")
    run.note(f"thresholds {model.thresholds}")
    test = archive.sample_ids(wavelength=193, feature="coronal_hole", split="test")
    pick = [test[i] for i in np.linspace(0, len(test) - 1, 8).astype(int)]
    imgs, labs = [], []
    for sid in pick:
        f = archive.frame(sid, 193, size=512)
        g = tone.percentile_clip(f.data, limits=(-0.7, 1.2)).image
        rgb = np.repeat(g[..., None], 3, -1) * 0.8
        p = probability_maps(model, sid, size=512)["coronal_hole"]
        # model probability as a red wash, label outline in cyan
        rgb[..., 0] = np.clip(rgb[..., 0] + 0.7 * p, 0, 1)
        m = archive.label_mask(sid, "coronal_hole", size=512)
        edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
        rgb[edge] = (0.2, 0.9, 1.0)
        imgs.append(rgb)
        labs.append(f"{sid[:10]} red=model p, cyan=label")
    review.contact_sheet(imgs, labs, columns=4).save(run.path("04_model_vs_label.png"))

    # probability histogram on disk: how binary is the model?
    f = archive.frame(pick[3], 193, size=512)
    p = probability_maps(model, pick[3], size=512)["coronal_hole"][f.on_disk()]
    hist, edges = np.histogram(p, bins=10, range=(0, 1))
    run.note(f"CH prob hist {pick[3]}: {hist.tolist()}")

with studio.run("immerse-native") as run:
    sid = "2015_12_28__23_59_47_84" if "2015_12_28__23_59_47_84" in archive._row else pick[-1]
    sid = [s for s in archive.sample_ids(wavelength=193) if s.startswith("2015_12_28")][0]
    crops, labs = [], []
    for wl, lim in ((193, (-0.7, 1.2)), (171, (-0.6, 1.1)), (304, (-0.5, 1.1))):
        f = archive.frame(sid, wl, size=4096)
        run.data_from(f)
        g = tone.percentile_clip(f.data, limits=lim).image
        # north polar CH region, disk centre, east limb
        for name, (y, x) in {"north": (700, 1700), "centre": (1800, 1800), "limb": (1800, 400)}.items():
            crops.append(g[y:y + 480, x:x + 480])
            labs.append(f"{wl} {name} 1:1 4096")
        run.note(f"{wl}: distinct values on disk {len(np.unique(f.data[f.on_disk()]))}, "
                 f"censored_low off-disk {f.censored_low[~f.on_disk()].mean():.2f}")
    review.contact_sheet(crops, labs, columns=3).save(run.path("05_native_crops.png"))
