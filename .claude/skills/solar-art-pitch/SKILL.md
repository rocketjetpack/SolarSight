---
name: solar-art-pitch
description: Pitch new solar art ideas built on SolarSight's data. Produces slates of 5–8 one-page concepts aimed at territory the project hasn't tried, grounded in how people have shown the Sun (sacred and architectural suns, painting, solar illustration, sun-made photography, land and light art, film and sound, viral images) and in what engages viewers. Pitches serve three audiences, the science public, a data-visualisation design crit and the studio. Use when asked for ideas, concepts, pitches, directions, a brainstorm, "what could we make", "something new to try", "what haven't we done", or options before making an art piece. Writes to art/pitches/. Making a chosen piece is data-art's job; charts are dataviz's.
---

# Pitching solar art

This skill finds ground the project hasn't covered yet and proposes pieces for it. A
pitch is a proposal: one page, honest about its risks, ending in a test cheap enough to
run that afternoon. Making the piece belongs to `data-art`.

Work the project has already made is background. Skim it to avoid duplicates, then
pitch away from it. It is not a template to extend or a taste filter.

## What a strong solar pitch has

These are distilled from the research in `references/`. Keep them in view at every step.

1. **The Sun lands somewhere.** The works people travel for make the Sun arrive on a
   place, a body or a date: a beam on a chamber floor, ray-hands on a family, a skyline
   you read the date from (Newgrange, Amarna, Chankillo). General radiance doesn't draw
   people; a lit floor does.
2. **Show the response, not the brightness.** Painters couldn't make paint bright enough,
   so they painted someone shielding their eyes (Claude, *Regulus*, Friedrich). EUV light
   has never been seen by an eye. A body, a drawn scale, or the instrument's own injury
   makes it read as light rather than a specimen.
3. **Earn the hook with this data.** Faces built from real coronal-hole masks, dates taken
   from the archive, scale drawn into the image. If any picture of the Sun would hook as
   well, the hook is borrowed.
4. **Awe opens a question; something else answers it.** Awe raises curiosity but worsens
   memory accuracy. The 2017 eclipse scored 4.9/10 for "I learned about the Sun". Put the
   one true thing beside the spectacle, not at its peak. Anticipation teaches more than the
   climax.
5. **Disagreement is content.** Willow leaves against granules, three witnesses to
   Turner's last sun, the Sun Stone's three faces, stellar models that disagree about
   Earth's end. SolarSight's annotators and model continue a 400-year habit of competing
   pictures. Show them as named authors, not as error.
6. **Exposing the mechanism doesn't break the spell.** Visitors walked behind Eliasson's
   Sun, Scheiner drew his helioscope into the plates, and lay viewers ask how much an
   image was manipulated. The colour tables, despiking, masks and model are material.
7. **The forbidden look is already in the data.** SDO stares on our behalf and slowly
   loses sensitivity doing it. That gives the dark theme safely. Never invite anyone to
   look at the real Sun.
8. **Answer the precedent and ship the null.** A 2026 solar piece is compared with NASA's
   reels, Doran, *Helios* and Eliasson. Say what yours does that they didn't, and be ready
   to show what random data would make of it.
9. **Small and many can beat one and big.** *Little Sun* and *LightSound* reached thousands
   of hands; monuments reach only the people who travel. Scale is a choice of meaning.

## Process

Each step has an output you can check. Use `templates/slate.md` for the session file.

### 1. Pin the ask
Note:
- **Audience:** the science public, the design-student crit, the studio, or all three.
- **Venue or scale.**
- **Medium limits.**
- **Deadline and budget.**

If the user gives no audience, the slate serves all three. Ask only if a constraint
would change every pitch, such as "for Tuesday's crit" or "must be printable".
**Output:** the header of the slate file.

### 2. Read the frontier
Load `references/frontier.md`. Spend a few minutes, no more:
- Skim `art/README.md` and `art/pitches/log.md`.
- Mark the cells the project already occupies and the ones other solar artists have
  saturated.
- Name 3–5 **empty regions**, each as a combination of axes, e.g. "sound × annotator
  disagreement × irreverent".
- Note rejected pitches so they aren't proposed again.
**Output:** the frontier read in the slate file.

### 3. Generate wide
Write 12–20 loglines before judging any of them. Use all four generators, at least three
loglines each:
- **Lineage.** Pick a precedent from `references/lineage.md` and ask what it would be
  with this data. Answer it, don't copy it.
- **Appeal.** Start from a mechanism in `references/appeal.md`, then find the data that
  earns it.
- **Data surprise.** Start from a least-used family, a day with public memory, a gap or a
  disagreement in `references/material.md`.
- **Edge.** Start from a territory in `references/edge.md`.

Each logline uses data-art's sentence: "A piece that makes you see/feel **X** by doing
**Y** to **Z**." Aim at least half of them into the empty regions from step 2.
**Output:** the long list.

### 4. Cut, then score
Cut a logline when any of these is true:
- the data is a pretext (random data would look the same)
- it uses a move from `references/worn-moves.md` unknowingly
- it fails on feasibility or licence (`material.md`)
- a solar physicist would object
- it duplicates a made piece or a rejected pitch

Score the survivors 1–3 on eleven criteria, visual pull first. Six are data-art's
(`../data-art/references/modes.md`):
1. **Motivated:** a viewer could feel why the data takes this form.
2. **True:** it survives a solar physicist's look.
3. **Surprising:** it shows something the standard solar movie doesn't.
4. **Holds alone:** it works as an image with no caption.
5. **Feasible:** the data, resolution and cadence support it.
6. **Not taken:** it isn't someone else's piece, unless it knowingly answers it.

The other five are for pitching:
- **Visual pull, scored first.** What does the eye see in the first second, at full
   scale? Is that the strongest thing in the data, shown big enough for its detail to
   land? A grid of small thumbnails, a captioned catalogue, or a piece whose interest
   lives in the text scores 1, and a 1 here cuts the pitch, however good the concept.
- **Hook:** the appeal mechanism is real and earned by the data.
- **Teaches:** a visitor leaves with one true thing.
- **Design argument:** it makes a point about visualisation a crit can debate.
- **New ground:** the number of frontier axes it opens for the project.

**Output:** the long list marked kept or cut, with reasons.

### 5. Write the slate
Write 5–8 pitches from `templates/pitch.md` into `art/pitches/<YYYY-MM-DD>-<slug>.md`.
Load `references/discourse.md` for the crit. Every design rationale gives the nested-model
lines (domain, abstraction, encoding) and the null, and answers its own hardest crit
question. For science-public pitches, apply the rules in `references/appeal.md` ("By
audience"): 20 seconds, five elements or fewer, one question label, scale drawn in, the
process visible. Then check the slate rules below.
**Output:** the slate file.

### 6. Report
In chat, give:
- the slate table: title, logline, its first, audience, medium tier, effort
- your recommended pick, with the reason. Recommend on visual pull and concept first,
  never because a pitch is the cheapest to test. The first slate's pick, *The Excluded*,
  was chosen for a verified premise and a quick proof, and the user judged the result
  "a tiled gallery of rejects"
- the weakest pitch, and why it's still in the slate

Give the path to the slate file. Don't render anything unless asked.

### 7. On a pick
1. Add the verdicts for every pitch to `art/pitches/log.md`: picked, shelved or
   rejected, with the user's reason.
2. For the pick, create `art/<slug>/brief.md` from data-art's template. Fill the concept,
   the precedents it answers and the rule from the pitch.
3. Invoke `data-art`. It starts at stage 1 (Immerse), and the pitch's proof test is the
   first thing to look at.

## Slate rules

- **Every pitch names its first:** what the project has never done that this does.
- **New ground:** at least two thirds of the pitches open two or more frontier axes.
- **Sequels:** at most one pitch extends existing work, and it must be declared as a
  sequel.
- **Spread:** at least 3 lineage eras, 3 appeal mechanisms and 2 media tiers across the
  slate.
- **Audiences:** at least one pitch each for the science public, the crit and the
  studio, plus one edge wild card.
- **Models:** at least one pitch uses no model output at all, and at least one makes the
  model its subject.
- **No two pitches share a core data operation.** "Per-pixel extreme over a window" can
  appear once at most.

## Hard rules

- **No political territory.** This is the user's choice: no climate, energy, nationalism
  or geopolitics as subject. Also guard against political symbols arriving by accident:
  rayed sunbursts of the Rising Sun kind, and the 12-spoke "Black Sun" wheel
  (`worn-moves.md`).
- **Eye and fire safety.** No live, participatory or sun-made pitch invites anyone to
  look at the real Sun. Anything with lenses or burning gets a safety line in its Effort.
- **Model output is prediction.** Label it as such, and say whose labels are whose.
  The model-versus-annotator question is open, and no pitch may settle it by sleight of
  hand.
- **Check quotes and counts.** A quote or figure goes into a pitch only if it is
  verified in the references or at its source. Every data claim (a count, a channel
  split, a date's coverage, a frame total) is measured from the sample indexes before it's
  written, never estimated. The first dry run got two wrong by guessing.
- **No self-praise.** Don't call your pitches beautiful, stunning or exciting. The hook,
  the lineage and the scores make the case.
- **Render only when asked.** A proof test is written down, not run, until the user picks
  a pitch or asks to see one.
- **New data is the user's decision.** A pitch may need data the project doesn't hold. If
  so, it says so in Effort and doesn't fetch the data.

## Effort tiers

| Tier | Meaning |
|---|---|
| toolkit now | `solarsight.art` and existing loaders |
| new code | new loaders or a new technique, roughly a day or more |
| new data | download beyond what's held; the user decides |
| fabrication or collaborator | printing services, sculpture, sound design, a venue |
| live infrastructure | real-time feeds, a server, or sensors |

## References

| Step | Load |
|---|---|
| 2 Frontier | `references/frontier.md` (axes, how to read it, 12 empty territories) |
| 3 Generate | `references/lineage.md` (about 120 precedents, one move each); `references/appeal.md` (10 mechanisms); `references/material.md` (data, days with public memory, limits); `references/edge.md` (three territories and their theory) |
| 3–5 Evidence | `references/history/` holds full entries with sources: `sacred-and-architectural.md`, `painting.md`, `illustration-and-photography.md` (with a sun-print process table), `installation-film-sound.md`, `popular-and-viral.md`. `references/audience-evidence.md` holds the studies behind the audience rules |
| 4 Cut | `references/worn-moves.md` (solar and dataviz clichés, symbol guardrails, corrected myths), `references/material.md` |
| 5 Write | `references/discourse.md` (venues, crit frameworks, 15 crit questions), `templates/pitch.md`, `templates/slate.md` |
| Data-art survey | `../data-art/references/survey.md` covers solar *data* artists and data-art theory. Use it for lineage alongside `lineage.md` |

Quotes and figures in the references were checked at their sources in November 2026,
except those marked **[unverified]**. Don't promote a marked claim into a pitch without
checking it.
