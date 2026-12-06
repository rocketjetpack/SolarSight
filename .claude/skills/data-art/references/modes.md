# Modes of data art

Load at stage 2 (find the idea). A mode is a stance toward the data: what the piece takes as
its subject and how it treats the evidence. These nine come from the survey (`survey.md`).
They are a thinking tool for generating divergent concepts, not genres to fill in.

**The spine-plus-counterweight rule.** Strong pieces take one mode as their spine and a
second as a counterweight that checks its typical failure. Name both in the brief.
- Rule-writer + Witness: strict rules applied to honest, raw data.
- Aggregator + Humanist: the many, then the one.
- Instrumentalist + Investigator: beautiful artefacts that also expose what the model gets
  wrong.
- Scale-shifter + Reducer: travel between scales with one clean mapping.
- Machine-perception + Witness: the model's view shown next to what the instrument recorded.

For ideation, generate at least one concept from each of three or more modes before
judging any of them.

---

## Rule-writer
- **Core move:** the system is the work; each render is one sample from a family.
- **Exemplars:** Molnár (*1% de désordre*), Nees (*Schotter*), LeWitt (wall drawings), Reas
  (*Process Compendium*), Hobbs (*Fidenza*, *Day Gardens*).
- **Asks of the data:** structure the rule can respond to: values, positions, boundaries.
- **Fits when:** the data has many comparable instances (868 dates, thousands of
  polygons) and you want a coherent series.
- **Solar version:** a prose rule that turns each coronal-hole polygon into marks, run over
  every labelled date; a Schotter-like sweep ordered by an activation value.
- **Risk:** the rule produces pleasant texture unrelated to the data (generative art with a
  data alibi). Data used only as a random seed fails the motivated-mapping test.
- **Counterweights:** Witness (keep the data raw and visible), Investigator.
- **Ideation prompt:** "Write the rule in three sentences a person could execute by hand."

## Instrumentalist
- **Core move:** the physics of the signal or the device is the medium.
- **Exemplars:** Laposky (*Oscillons*), Ikeda (*datamatics*), Semiconductor (*Brilliant
  Noise*), Eliasson (mono-frequency light), Druckmüller (enhancement as art).
- **Asks of the data:** knowledge of how it was made: passbands, detector response,
  compression, cadence, saturation.
- **Fits when:** the instrument's character is visible in the data and worth showing.
- **Solar version:** each AIA passband as its own temperature "voice"; JPEG2000 blocking and
  8-bit banding inside coronal holes treated as texture; saturation and blooming at flares
  kept.
- **Risk:** fetishising artefacts until the Sun disappears; pure spectacle.
- **Counterweights:** Witness, Reducer.
- **Ideation prompt:** "What does this instrument do to the light that a viewer never sees?"

## Witness
- **Core move:** a direct, autographic trace; time recorded as it happened, gaps included.
- **Exemplars:** Galileo/Castelli sunspots, Carrington's flare sketch, Ross (*Solar Burn*),
  solargraphy, Paterson (*Totality*), Viégas & Wattenberg (*Wind Map*).
- **Asks of the data:** a fixed sampling rule applied without cherry-picking.
- **Fits when:** the archive's regularity and its gaps are themselves meaningful.
- **Solar version:** one frame per day at the same UTC time, every day the archive has, in
  order, with missing days left blank; a per-pixel maximum over a year (a digital
  solargraph).
- **Risk:** literalness that reads as a data dump; no point of view.
- **Counterweights:** Rule-writer, Reducer, Scale-shifter.
- **Ideation prompt:** "What would the Sun draw if we only set up the apparatus and stepped
  back?"

## Aggregator
- **Core move:** many become one (an archetype), or one is found among many.
- **Exemplars:** Salavon (averaged images), Chris Jordan (*Running the Numbers*), Koblin
  (*Flight Patterns*), Knowlton & Harmon, Benson (archive curation).
- **Asks of the data:** many aligned instances; alignment choices are authorial.
- **Fits when:** the collection says something no single image can.
- **Solar version:** the mean Sun of 2012–2015 per channel; the mean of every patch the model
  calls a coronal hole; a mosaic of all 4,440 labelled outlines (1,495 CH, 2,945 AR; see
  `solarsight.md`) that resolves into a disk.
- **Risk:** mush. Averages lose the individual, and big counts numb.
- **Counterweights:** Humanist (return to one instance), Investigator.
- **Ideation prompt:** "What appears only when you stack all of them?"

## Investigator
- **Core move:** data as evidence and argument; naming, dating, coding confidence.
- **Exemplars:** Du Bois (1900 portraits), Nightingale, Haacke (*Shapolsky et al.*),
  Lombardi, Forensic Architecture, Ọnụọha (*Library of Missing Datasets*).
- **Asks of the data:** provenance, uncertainty, and the honesty to show both.
- **Fits when:** there is a real question or disagreement in the data.
- **Solar version:** the documented model–annotator disagreement (`notes/TrainingStatus.md`):
  objects the model finds that the labels don't, labels the model rejects, May–June 2015's
  coverage anomaly; line style for verified vs inferred, Lombardi-style.
- **Risk:** dry, didactic, a chart with ambitions.
- **Counterweights:** Instrumentalist (beauty), Reducer (one clean device).
- **Ideation prompt:** "What is contested here, and who decided?"

## Machine-perception
- **Core move:** the model's way of seeing is the subject.
- **Exemplars:** Akten (*Learning to See*: a U-Net "can only see through the filter of what
  it already knows"), Ridler (labelling is authorship), Paglen (the apparatus), Albrecht,
  Legrady (self-organizing map), MORAKANA (*Cumulus*).
- **Asks of the data:** access to the model's internals: activations, probabilities,
  attributions, failure cases.
- **Fits when:** the model is part of what the piece is about. In SolarSight it often is,
  and this is the niche other solar art leaves open.
- **Solar version:** the AIA input beside the U-Net's probability map; activation channels
  as small multiples; sigmoid uncertainty as haze; a disk drawn only where model and
  annotator disagree.
- **Risk:** "look, AI" novelty; latent-space soup that no longer reads as the Sun.
- **Counterweights:** Witness (the instrument's record beside the model's), Investigator.
- **Ideation prompt:** "What does the network see that we don't, and what does it refuse to
  see?"

## Humanist
- **Core move:** small data, hand marks, visible decisions, imperfection.
- **Exemplars:** Lupi and Posavec (*Dear Data*), Chalabi (wobbly lines), Shirley Wu (ink and
  gaps), Fragapane (organic forms), Annie Maunder's hand-ruled butterfly.
- **Asks of the data:** a scale a person can hold; the human choices made explicit.
- **Fits when:** the piece should be intimate, or the people behind the data matter (the
  SCSS-Net annotators, the Zooniverse reviewers).
- **Solar version:** one coronal hole's life across the days it was labelled, drawn as a
  personal record; boundary wobble encoding the annotator's uncertainty; a legend as art.
- **Risk:** preciousness; faux-handmade as a filter.
- **Counterweights:** Aggregator, Rule-writer.
- **Ideation prompt:** "Whose decisions shaped this data, and where are their hands visible?"

## Scale-shifter
- **Core move:** travel between human and cosmic scale.
- **Exemplars:** the Eameses (*Powers of Ten*), Jerram (*Helios*, *Museum of the Moon*), Ikeda,
  Denes.
- **Asks of the data:** multiple resolutions; a stated physical scale.
- **Fits when:** the piece should make size felt: a 0.6″ pixel is about 435 km on the Sun.
- **Solar version:** a print where the whole disk reads from across the room and single AIA
  pixels read at arm's length; a zoom from full disk to one active-region loop.
- **Risk:** awe as the only content. *Helios* already does awe at physical scale.
- **Counterweights:** Reducer, Humanist.
- **Ideation prompt:** "At what distance does this stop being the Sun and start being data?"

## Reducer
- **Core move:** one variable, one mapping, executed perfectly.
- **Exemplars:** Hawkins (warming stripes), Craft/Saville (CP1919 → *Unknown Pleasures*),
  Maunder's butterfly, Celmins, Turrell.
- **Asks of the data:** one quantity that carries the meaning.
- **Fits when:** there is a single strong signal: coronal-hole area per rotation, the solar
  cycle in total AR count.
- **Solar version:** stripes of coronal-hole area per Carrington rotation, 2012–2015;
  latitude × time of every labelled AR (a butterfly-diagram fragment).
- **Risk:** a chart with the axes removed. Cliché, if the idiom is borrowed unknowingly
  (ridgelines).
- **Counterweights:** Witness (the raw record nearby), Instrumentalist.
- **Ideation prompt:** "If the piece could show one number, which one?"

---

## Choosing between concepts

Score each candidate concept 1–3 on each criterion. Prefer the highest total, and break ties
with the user if they're around.
- **Motivated:** a viewer could feel why the data takes this form.
- **True to the data:** it survives a solar physicist's look without misrepresenting.
- **Surprising:** it shows something the standard AIA movie doesn't.
- **Holds alone:** it works as an image with no caption (Mohr's test).
- **Feasible:** the data, resolution and cadence support it (`solarsight.md`).
- **Not taken:** it isn't Doran's cinema, *Helios*'s awe, or a ridgeline cliché, unless it
  knowingly answers them.
