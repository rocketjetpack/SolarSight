# Years: single-frame, high-resolution pieces from the whole archive

*Piece slug:* `years`. *Started:* 2026-11-21. *Scale:* full piece. This is the third
attempt at the user's request. *The Narrows* and *The Turning* were sound but visually
uninteresting. "Darkest Pass" (the pilot) works because it is high-resolution, a single
frame, the real Sun, and one operation.

## 1. Observations (immerse-time, sketch-stacks, sketch-mosaics, sketch-butterfly, round 2–3)

1. Four-year mean and median per channel are smooth disks with faint latitude belts. The
   average Sun is bland.
2. **Four-year max is painterly:** two belts of stacked bright structures. 94 and 335 Å
   show flame-like swirls at the belt edges; 304 adds prominence spikes at the limb.
3. Four-year min at 193 and 211 Å is an eclipse-like dark mottled disk inside a bright
   ring. 94 Å min shows a faint cross through the centre, likely the detector's quadrant
   seams.
4. Standard deviation over time is Jupiter-like: two bright active belts, a dark equator,
   dark poles.
5. Percentile stacks (p90, p98) are as bland as the mean. The texture lives in the
   extremes.
6. Max-stack window: 1–3 rotations keep the flames distinct; 1 year is dense; 4 years
   saturates in the belts.
7. **Colouring the max by its date shows Spörer's law:** the belts' outer edges peaked in
   2012, their inner edges in 2015. Rotation smears longitude but never latitude.
8. Black specks in the first colour sketches came from a float32 NaN (sin π slightly
   negative under a fractional power) plus a 1% clip to black.
9. Central-meridian slit-scans over 1,460 days are noisy stripes full of gaps.
10. Coronal-hole cut-outs, packed largest first, read like cut paper or calligraphy. The
    size gradient gives structure.
11. Active-region cut-outs are all similar blobs; less interesting.
12. The rotation calendar (one small disk per day, one row per rotation) reads as punched
    tape: the archive's gaps make the pattern.
13. Placing cut-outs at date × latitude (Maunder's butterfly) is sparse: 2012–2015 is the
    top of one cycle, so no wings form.
14. "Extremes" (whichever of min or max departs further from the median) looks like cracked
    marble: chaotic.
15. With a tone range specific to coronal holes (−1.3 … −0.2), the cut-outs' interiors show
    bright points and wash-like rims.
16. **Date-ordered cut-outs read as lines of an unknown script,** asemic writing whose
    glyphs are real coronal holes, darker ink where the hole is darker.
17. The 94 Å polar regions in the max stack are speckled (maxima of low-count noise).
18. The off-limb max is a soft corona halo; coloured by date it is noise, so it stays
    uncoloured.

## 2. Concepts explored

Four-year mean / median / std Suns · max stacks by window · min stacks (eclipse) ·
**When** (max coloured by date) · Extremes · central-meridian slit-scans · Carrington
tapestry · rotation calendar · specimen drawers (CH, AR) · **Script** (date-ordered
cut-outs) · cut-out butterfly diagram.

**Shortlist and choice:** **When** (spine: Aggregator; counterweight: Witness, a fixed
rule over every observation) and **Script** (spine: Humanist, the annotators' outlines as
glyphs; counterweight: Rule-writer, date order with no curation). Runners-up: the
eclipse min stack; the specimen drawer.

**Precedents:**
- **Solargraphy; Charles Ross:** accumulation as form.
- **Jason Salavon:** the many becoming one.
- **Maunder's butterfly:** time × latitude made visible.
- **Script:** asemic writing (Cy Twombly, Xu Bing), Graves's lunar maps, Ridler's labels.

## 3. Fidelity contract

**When.** Documentary: every pixel is the true four-year maximum at that disk position, and
its colour is the true date of that maximum.

| Data | Visual | Mapping |
|---|---|---|
| Max over 2012–2015 (relative_log) | Lightness | Percentile clip 0.1–99.8 on the disk, gamma, L 0.04–0.93 |
| Date of the max | Ink mix | Ochre (2012-01) → slate (2015-12), linear in time, OKLab |
| Off-limb max ≤ 1.12 R☉ | Neutral glow | Same lightness, no colour, fading to the ground |

**Script.** Documentary marks, interpretive arrangement. Every glyph is one labelled
coronal hole: the annotators' polygon, filled with that day's 193 Å, at true relative
scale. Reading order is date order. Ink density is the hole's own darkness.

## 4. Format

Both are single still prints. When: 4096 px square from native frames. Script: a portrait
sheet from 2048-scale crops, on paper.
