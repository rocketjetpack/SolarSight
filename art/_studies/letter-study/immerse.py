"""Stage 1: look at the material before deciding anything.

Contact sheets only; no art decisions. Grey ramps here are for looking, not for the piece.
"""

import numpy as np

from solarsight.art import review, tone
from solarsight.art.sources import SolarArchive
from solarsight.art.studio import Studio

archive = SolarArchive()
studio = Studio("letter-study", source_root="art/_studies", output_root="outputs/art/_studies")
LIMITS = {94: (-0.5, 1.5), 131: (-0.5, 1.3), 171: (-0.6, 1.1), 193: (-0.7, 1.2),
          211: (-0.7, 1.3), 304: (-0.5, 1.1), 335: (-0.4, 1.4)}


def grey(frame):
    return tone.percentile_clip(frame.data, limits=LIMITS[frame.wavelength]).image


with studio.run("immerse", params={"limits": LIMITS}) as run:
    s = archive.samples.sort_values("time")
    both = s[s.has_coronal_hole.astype(bool) & s.has_active_region.astype(bool)]
    sid = both.sample_id.iloc[len(both) // 2]
    run.note(f"channels date {sid}")

    # 1. seven channels, one date, temperature order
    order = [304, 131, 171, 193, 211, 335, 94]
    imgs, labels = [], []
    for wl in order:
        f = archive.frame(sid, wl, size=512)
        run.data_from(f)
        imgs.append(grey(f))
        labels.append(f"{wl}A {sid[:10]}")
    review.contact_sheet(imgs, labels, columns=4).save(run.path("01_channels.png"))

    # 2. 193 across four years: 16 evenly spaced dates
    ids = archive.sample_ids(wavelength=193)
    pick = [ids[i] for i in np.linspace(0, len(ids) - 1, 16).astype(int)]
    imgs = [grey(archive.frame(p, 193, size=384)) for p in pick]
    review.contact_sheet(imgs, [p[:10] for p in pick], columns=4).save(run.path("02_193_years.png"))

    # 3. labels over 193 (CH) and 171 (AR) on four dates with both
    sheet, labs = [], []
    for p in both.sample_id.iloc[np.linspace(0, len(both) - 1, 4).astype(int)]:
        for wl, feat, col in ((193, "coronal_hole", (0.2, 1.0, 0.4)), (171, "active_region", (1.0, 0.5, 0.1))):
            g = grey(archive.frame(p, wl, size=512))
            rgb = np.repeat(g[..., None], 3, -1)
            m = archive.label_mask(p, feat, size=512)
            edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
            rgb[edge] = col
            sheet.append(rgb)
            labs.append(f"{p[:10]} {wl} {feat[:2]}")
    review.contact_sheet(sheet, labs, columns=4).save(run.path("03_labels.png"))
