# Edge: the forbidden look, the dark Sun, the apparatus and the joke

Scope: the ideas behind the three allowed edge territories for SolarSight pitches. (a) Apparatus
critique: who makes, colours and cleans solar images, and machine learning as an author. (b) Dark and
bodily: the Sun that cannot be looked at, burning, melancholy, the Sun's death, eye damage. (c)
Irreverent and pop: camp, pareidolia, humour. It skips what `survey/theory.md` and
`survey/contemporary.md` already cover (Manovich's anti-sublime, Viégas & Wattenberg, Kosara, Drucker's
*capta*, Lupi, Tufte, Jansen & Dragicevic, Kessler's Hubble sublime, Rector's presentation imaging).
Political themes are out of scope, so Bataille's political passages are left out.

Researched November 2026. **[unverified]** marks claims not confirmed at a linked source. The web-search
budget ran out partway through; later items were checked by fetching known pages directly, and the
remaining gaps are flagged.

**Paths and data (added on review):** `survey/…` paths refer to the data-art skill's survey, `../../data-art/references/survey/`. The multi-annotator outlines are MAGFiLO *filaments*; coronal-hole disagreement is label against model. The 2024–26 synoptic data is held as ~44-minute stacks (`material.md`).

## The three territories at a glance

Load at step 3 (the *edge* generator). The user allows three territories: apparatus
critique, dark and bodily, and irreverent and pop. **Political themes are out**: no
climate, energy, nationalism or geopolitics as subject. Each edge has to be **earned by the
data**. Edge without data is posturing. Read the Guardrails at the end before pitching
any of it.

| Territory | What it's about | Ready frames | The data that earns it |
|---|---|---|---|
| **Apparatus critique** | who makes, colours, cleans and labels the Sun; the model as an author | *Victory over the Sun* (capture); Plato's cave (copies of copies); Schrijver's 2010 colour tables; despiking and degradation (aiapy); Vertesi; PRIMO's learned prior | the colour tables; QC exclusions (the Venus transit dropped as a "calibration image"); label against model; filament annotators; activations; the model run on what it shouldn't understand |
| **Dark and bodily** | the look you can't hold; burning; melancholy; the Sun's death; eye damage | La Rochefoucauld 26; Bataille's two suns; Nerval's *soleil noir* and Kristeva; Burke's "certain distances"; Icarus and Auden's indifference; Schröder & Smith on the red giant | AIA's sensitivity loss (an instrument going slowly blind); saturated flare cores; coronal holes as literal black suns; the quiet months of the 2019 minimum; flares at true small scale |
| **Irreverent and pop** | the Sun's faces, camp, jokes, kitsch used knowingly | Sontag (naive camp beats deliberate camp); pareidolia (Liu 2014, Wardle 2020/2022); humour research (Riesch, Yeo); the Sun Baby, the Angry Sun, the emoji (`history/popular-and-viral.md`) | a face detector over 6,000 days with its false-positive rate; the U-Net's straight-faced segmentation of a face; the smiling Sun's real coronal holes |

**Three rules from the synthesis below:**
- **The forbidden look is already in the data.** SDO stares for us and degrades, so the
  dark theme never needs anyone to look at the Sun.
- **A joke needs a control.** Pair a gag with its null (shuffled frames, the
  false-positive rate) so the viewer leaves knowing something.
- **Credit, don't sneer.** The colour tables and despiking are documented choices made by
  named people. Present them as choices, never as fakery.

---

## (b) Dark and bodily

### Georges Bataille, "Rotten Sun" (1930) and "The Solar Anus" (written 1927, published 1931)
- **The idea:** There are two suns. The one not looked at is "perfectly beautiful": noon, serenity,
  elevation. The one stared at implies madness, "refuse or combustion". The summit and the fall merge,
  and Icarus is the myth that "splits the sun in two". "The Solar Anus" adds that the world is parody,
  and that people, unlike plants, turn away from the Sun. Both texts are sexual and violent; use the
  ideas, not the imagery.
- **Key line:** "The sun, from the human point of view (in other words, as it is confused with the notion
  of noon) is the most elevated conception. It is also the most abstract object, since it is impossible
  to look at it fixedly at that time of day." "In the same way that the preceding sun (the one not
  looked at) is perfectly beautiful, the one that is scrutinized can be considered horribly ugly." And:
  "Human eyes tolerate neither sun, coitus, cadavers, nor obscurity, but with different reactions."
  (trans. Allan Stoekl with Carl R. Lovitt and Donald M. Leslie Jr., *Visions of Excess*, University of
  Minnesota Press, 1985, pp. 57–58 and 8.)
- **Artists who used it:** "Rotten Sun" was written for a *Documents* tribute to Picasso, the one painter
  in whom Bataille finds "a blinding brilliance". "The Solar Anus" was first published by Galerie Simon
  with drypoints by André Masson (notes in the same edition).
- **Pitch use:** The two suns are SolarSight's two image states. NASA's colour-tabled, despiked public
  frame is the sun not looked at; the scrutinised one is the raw record (saturated flare cores, hot
  pixels, degradation). A diptych of one moment in both states. "Parody" also fits the model: a mask is
  "the same thing in a deceptive form".
- **Sources:** [Visions of Excess, Internet Archive](https://archive.org/download/georges-bataille-visions-of-excess-selected-writings-19271939) (publication notes: *Documents* 2nd year, no. 3, 1930; "Solar Anus" written 1927, OC I 81–86).

### Georges Bataille, *The Accursed Share*, vol. I (1949 **[unverified]**; English 1988)
- **The idea:** General economy. Living matter receives more energy than it can use; the excess must be
  spent, gloriously or catastrophically. The Sun is the model of giving without return.
- **Key line:** "The origin and essence of our wealth are given in the radiation of the sun, which
  dispenses energy—wealth—without any return. The sun gives without ever receiving." (trans. Robert
  Hurley, Zone Books, 1988, p. 28; dashes in the print may differ from the scan.)
- **Artists who used it:** None confirmed.
- **Pitch use:** A ledger with only a debit column: the integrated EUV output of every day, 2010–2026,
  set as a cash-book that never balances, the solar cycle as the rhythm of spending. The number is real
  and the asymmetry is literal.
- **Sources:** [Zone Books vol. I (Warwick course PDF)](https://warwick.ac.uk/fac/arts/english/currentstudents/pg/masters/modules/charlesdickens/1988_bataille_theaccursedshare_v1_essayongeneraleconomy.pdf).

### Gérard de Nerval, "El Desdichado" (1854)
- **The idea:** The disinherited speaker, whose only star is dead, carries the black sun of melancholy as
  an emblem on his lute: a light that gives darkness.
- **Key line:** "Je suis le ténébreux, — le veuf, — l'inconsolé, / Le prince d'Aquitaine à la tour
  abolie : / Ma seule étoile est morte, — et mon luth constellé / Porte le Soleil noir de la
  Mélancolie." (*Les Chimères*; Wikisource text of the Michel Lévy 1856 printing, first edition 1854.)
- **Artists who used it:** Kristeva (below).
- **Pitch use:** Coronal holes are a real black sun: dark in EUV because the field lines open and plasma
  escapes as fast solar wind. A *Soleil noir* built only from 16 years of coronal-hole masks, including
  where the labels and the model disagree (2012–15), is melancholy that is also correct physics.
- **Sources:** [Wikisource](https://fr.wikisource.org/wiki/El_Desdichado).

### Julia Kristeva, *Black Sun: Depression and Melancholia* (1987; English 1989)
- **The idea:** Melancholia as an inability to mourn a lost, unnameable "Thing". The black sun is
  depression's glare, dark and dazzling at once. Chapters on Holbein's *Dead Christ* and on Nerval
  **[unverified: from publisher listings in search results]**.
- **Key line:** "Where does this black sun come from? Out of what eerie galaxy do its invisible,
  lethargic rays reach me, pinning me down to the ground, to my bed, compelling me to silence, to
  renunciation?" (trans. Leon S. Roudiez, Columbia UP, 1989, p. 3, as quoted by Albayrak 2022; not
  checked against the book.)
- **Artists who used it:** Lars von Trier's *Melancholia* (2011): a rogue planet collides with Earth;
  "Trier's initial inspiration for the film came from a depressive episode he suffered" (Wikipedia).
  Reading the film through Kristeva is a critics' move **[unverified]**.
- **Pitch use:** The years around the 2019 solar minimum, when the disk is quiet for months, give a
  portrait of lethargy that the data supplies. The Sun is the subject; diagnose no one.
- **Sources:** [Albayrak, *DTCF Dergisi* 62.1 (2022)](https://dergipark.org.tr/en/download/article-file/1955223); [fr.wikipedia](https://fr.wikipedia.org/wiki/Julia_Kristeva) (*Soleil noir*, Gallimard 1987; a footnote there says Fayard); [Melancholia](https://en.wikipedia.org/wiki/Melancholia_(2011_film)).

### François de La Rochefoucauld, *Maximes*, no. 26 (1665)
- **The idea:** Two things cannot be held in a steady gaze: the Sun and death.
- **Key line:** "Le soleil ni la mort ne se peuvent regarder fixement." (Maxim XXVI, marked "éd. 1",
  the 1665 first edition.)
- **Artists who used it:** Bataille's "impossible to look at it fixedly" echoes it (no citation found).
- **Pitch use:** SDO stares so we do not have to, and pays for it: AIA's EUV channels lose sensitivity,
  partly from "the decrease in detector sensitivity following (E)UV exposure" (aiapy). *Fixement*: 16
  years of daily frames paired with the degradation curve, an instrument going slowly blind.
- **Sources:** [Wikisource, *Maximes*](https://fr.wikisource.org/wiki/Maximes); [aiapy degradation](https://aiapy.readthedocs.io/en/stable/generated/gallery/instrument_degradation.html).

### Icarus: Ovid, *Metamorphoses* VIII; *Landscape with the Fall of Icarus*; Auden, "Musée des Beaux Arts" (1938)
- **The idea:** Ovid gives the warning, the delight, the melting and the fall, watched by an angler,
  shepherd and ploughman. The Brussels painting shows those bystanders carrying on while Icarus is a pair
  of legs in the corner. Auden reads it as the world's indifference to suffering. The painting is
  probably not by Bruegel: technical examination in 1996 made the attribution "very doubtful";
  radiocarbon dating of the canvas in 1998 (Royal Institute for Cultural Heritage, Belgium, with
  Utrecht) concluded Bruegel could not have painted on it; J. Reisse challenged that dating in 2006; a
  later study argued for a panel transferred to canvas. Composition c. 1558.
- **Key line:** Ovid (trans. A. S. Kline): "Let me warn you, Icarus, to take the middle way"; "His
  nearness to the devouring sun softened the fragrant wax that held the wings". The museum: "It is
  doubtful the execution is by Bruegel the Elder, but the composition can be said with certainty to be
  his." Auden: "how everything turns away / Quite leisurely from the disaster; the ploughman may / Have
  heard the splash, the forsaken cry, / But for him it was not an important failure; the sun shone / As
  it had to on the white legs disappearing into the green / Water" (OpenLearn text; *Collected Poems*,
  ed. Mendelson, p. 179; first published 1940 in *Another Time*).
- **Artists who used it:** William Carlos Williams (1962): "a splash quite unnoticed". Bataille ("Rotten
  Sun"). Ovid's own date (c. 8 CE) **[unverified]**.
- **Pitch use:** Two edges. Indifference: "the sun shone / As it had to"; in the daily sweep or the ~44-minute
  synoptic stacks an X-class flare is a small bright patch while the disk carries on; frame it like Bruegel, in a corner,
  at true scale. Hubris: "the middle way" is a training objective; show where the U-Net's confidence
  stays high far from its training data (flare days, eclipse-season frames) while accuracy falls.
  The disputed attribution doubles as apparatus critique: who drew this coronal hole?
- **Sources:** [Kline, Book VIII](https://www.poetryintranslation.com/PITBR/Latin/Metamorph8.php); [Wikipedia, the painting](https://en.wikipedia.org/wiki/Landscape_with_the_Fall_of_Icarus); [OpenLearn 4.3](https://www.open.edu/openlearn/history-the-arts/icarus-entering-the-world-myth/content-section-4.3); [RPO](https://rpo.library.utoronto.ca/content/musee-des-beaux-arts).

### Edmund Burke, *A Philosophical Enquiry into ... the Sublime and Beautiful* (1757)
- **The idea:** The sublime comes from pain and danger felt at a safe distance; the beautiful is small,
  smooth and light. Ordinary light is not sublime; the Sun's light on the eye is. Extreme light acts
  like darkness.
- **Key line:** "Mere light is too common a thing to make a strong impression on the mind"; "such a light
  as that of the sun, immediately exerted on the eye, as it overpowers the sense, is a very great idea."
  "Extreme light, by overcoming the organs of sight, obliterates all objects". On distance: "When danger
  or pain press too nearly, they are incapable of giving any delight, and are simply terrible; but at
  certain distances, and with certain modifications, they may be, and they are delightful". And "beauty
  should not be obscure; the great ought to be dark and gloomy". (Wikisource, 1757 Dodsley text.)
- **Artists who used it:** See the "data sublime" and Kessler in `survey/theory.md`.
- **Pitch use:** "Certain distances ... certain modifications" describes SDO: a filtered instrument in
  orbit makes the dangerous thing delightful. Show the modification (filter, colour table, mask) as the
  price of the delight. Burke's afterimage of "two black spots" suggests following a flare frame with
  its inverse.
- **Sources:** [Part II, Light](https://en.wikisource.org/wiki/A_Philosophical_Enquiry_into_the_Origin_of_our_Ideas_of_the_Sublime_and_Beautiful/Part_II/Chapter_15); [Part I](https://en.wikisource.org/wiki/A_Philosophical_Enquiry_into_the_Origin_of_our_Ideas_of_the_Sublime_and_Beautiful/Part_I/Chapter_7); [Part III](https://en.wikisource.org/wiki/On_the_Sublime_and_Beautiful/Part_III/Chapter_27).

### The Sun's death: Schröder & Connon Smith, "Distant future of the Sun and Earth revisited" (2008)
- **The idea:** Stellar models with detailed mass loss. The main sequence ends at a solar age of about
  10 Gyr; the Sun is 4.58 Gyr old, so that is about 5.4 Gyr from now. Then the red-giant branch.
- **Key line:** "At an age of 12.167 Gyr, the Sun will have reached the tip of the RGB, with a maximum
  luminosity of 2730 L⊙"; it "should reach R= 256 R⊙= 1.2 au"; "planet Earth will not be able to
  escape engulfment"; "there will be no regular solar planetary nebula (PN)". Sooner: "about one billion
  years before the solar flux has increased by the critical 10 per cent." (*MNRAS* 386:155–163,
  doi:10.1111/j.1365-2966.2008.13022.x.)
- **Artists who used it:** H. G. Wells, *The Time Machine*, ch. XI: "the huge red-hot dome of the sun had
  come to obscure nearly a tenth part of the darkling heavens" (novel 1895 **[unverified]**). Katie
  Paterson, *All the Dead Stars* (2009), *Dying Star Doorbell* (2010) and *The Dying Star Letters*
  (2011–): a doorbell sound "faint and undramatic – a crackling hum", and for each dying-star event a
  handwritten letter "to the gallerist at the Haunch of Venison Gallery in London announcing the demise"
  (Warwick Art Collection).
- **Pitch use:** Models disagree: Sackmann, Boothroyd & Kraemer (1993) have Earth escaping
  **[unverified]**; Schröder & Smith have it engulfed. That disagreement about the Sun's end matches the
  annotators' disagreement about its present. On a 7.6-Gyr strip the whole 16-year sweep is under a
  pixel wide. Paterson's letters suggest a formal notice for every active region that decayed in the
  sweep, or for every feature the model never detected; the bureaucratic tone stops it turning maudlin.
- **Sources:** [MNRAS](https://academic.oup.com/mnras/article/386/1/155/977315); [Wells](https://standardebooks.org/ebooks/h-g-wells/the-time-machine/text/single-page); [Warwick](https://warwick.ac.uk/services/art/artist/katiepaterson/wu0924/); [Paterson](https://share.katiepaterson.org/wp/?p=121).

### Eye damage and the forbidden look: eclipse retinopathy (2001, 2018) and Galileo's blindness
- **The idea:** Looking at the Sun can burn the fovea; damage is often temporary but can be permanent.
  The story that Galileo blinded himself observing the Sun is unsupported: his solar work was made near
  sunrise and sunset and later by projection, decades before he went blind. Current hypotheses are
  uveitis with secondary glaucoma, possibly from a sero-negative arthropathy (Watson, *Survey of
  Ophthalmology* 54:630–640, 2009).
- **Key line:** UK study of the 11 August 1999 eclipse: 70 cases of reported visual loss, mean age 29.5,
  abnormal macula in 84% at presentation, and "There were no recorded cases of permanent visual loss"
  (Michaelides, Rajendram, Marshall & Keightley, *Eye* 15:148–151, 2001). A 2017-eclipse case imaged
  with adaptive optics showed disruption of the foveal cone mosaic (Wu et al., *JAMA Ophthalmology*
  136:82–85, 2018) **[unverified: details from search summaries]**. On Galileo, ophthalmologist M. E.
  Mulder: "Absolute blindness, so far as I know, has never been caused by it." Galileo's second letter to
  Welser (14 August 1612) credits "his pupil Benedetto Castelli" with projection (Andrew T. Young).
- **Artists who used it:** None found.
- **Pitch use:** The forbidden look belongs in the piece as a machine injury (sensitivity loss, saturated
  flare pixels, blooming), never as an invitation to look. Castelli's projection, the Sun cast onto
  paper, is the historical safe look and a ready installation form for SDO frames.
- **Sources:** [Europe PMC, Michaelides 2001](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:11339579%20AND%20SRC:MED&resultType=core&format=json); [Europe PMC, Watson 2009](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:19682627%20AND%20SRC:MED&resultType=core&format=json); [Young](https://aty.sdsu.edu/vision/Galileo.html); [NASA eclipse safety](https://science.nasa.gov/eclipses/safety/).

### Plato, *Republic* VI–VII, and Nietzsche, *Thus Spake Zarathustra*, Prologue (brief)
- **The idea:** Plato's Sun is "the child of the good", "the author of sight" and of "generation and
  nourishment and growth"; the freed prisoner is dazzled. Nietzsche opens with Zarathustra addressing the
  Sun as a giver that needs receivers. (Dates c. 375 BCE and 1883 **[unverified]**.)
- **Key line:** Plato (Jowett): "When he approaches the light his eyes will be dazzled"; "in the world of
  knowledge the idea of good appears last of all, and is seen only with an effort". Nietzsche (trans.
  Thomas Common): "Thou great star! What would be thy happiness if thou hadst not those for whom thou
  shinest!"
- **Artists who used it:** Too many to list; use sparingly.
- **Pitch use:** The cave is the training pipeline: annotators drew on colour-tabled images, and the
  U-Net learns from their outlines, shadows of shadows. Show the chain of copies. Zarathustra's line fits
  the archive: tens of thousands of frames almost no one will see.
- **Sources:** [Republic VII](https://classics.mit.edu/Plato/republic.8.vii.html); [Republic VI](https://classics.mit.edu/Plato/republic.7.vi.html); [Zarathustra](https://standardebooks.org/ebooks/friedrich-nietzsche/thus-spake-zarathustra/thomas-common/text/prologue).

---

## (a) Apparatus critique

### Kruchenykh, Matyushin, Khlebnikov and Malevich, *Victory over the Sun* (1913)
- **The idea:** A Futurist opera in which Strongmen capture the Sun. Tate: the characters "aimed to
  abolish reason by capturing the sun and destroying time." The black square first appeared in 1913 "as
  the design for a stage curtain"; the first *Black Square* painting is dated 1913 but was probably
  painted in 1915.
- **Key line:** "We've torn up the sun its roots still fresh" and "The Iron Age sun has died!" (trans.
  Larissa Shmailo). Malevich, 1927: "In the year 1913, trying desperately to free art from the dead
  weight of the real world ... I took refuge in the form of the square" (via Tate).
- **Artists who used it:** Re-staged in Shmailo's translation at LACMA (1980) and the Hirshhorn (1980–81).
- **Pitch use:** Segmentation is capture: the U-Net locks the Sun into pixels and classes, and a
  coronal-hole mask on black already looks Suprematist. Masks shown as compositions, with the true image
  as the curtain lifting.
- **Sources:** [Tate](https://tate.org.uk/art/artists/kazimir-malevich-1561/five-ways-look-malevichs-black-square); [Shmailo translation](https://intranslation.brooklynrail.org/russian/victory-over-the-sun/); [translator's note](https://intranslation.brooklynrail.org/archive/opera-libretto/).

### Karel Schrijver, AIA "standard" colour tables (`aia_lct.pro`, 2010)
- **The idea:** The familiar AIA colours are a script. It loads IDL colour table 3 and builds each
  channel's palette by reassigning the red, green and blue curves and adding linear, square-root and
  squared ramps; 304 uses table 3 unmodified.
- **Key line:** Header: "procedure to load 'standard' color tables for AIA images"; Karel Schrijver,
  2010/04/12; HMI wavelengths added 2014–15. The SDO site describes 171 as "Quiet corona, upper
  transition region" and 193 as "Corona and hot flare plasma".
- **Artists who used it:** Nearly every SDO image in circulation.
- **Pitch use:** The public's "true" Sun is a 2010 design decision. Show one day under all ten tables, or
  print the ramp curves as the artwork's key. Documented and honest, with no hint of conspiracy.
- **Sources:** [aia_lct.pro](https://hesperia.gsfc.nasa.gov/ssw/sdo/aia/idl/pubrel/aia_lct.pro); [SDO channels](https://sdo.gsfc.nasa.gov/data/channels.php).

### Cleaning the record: AIA level-1 processing (aiapy documentation)
- **The idea:** Level-1 data are already cleaned. Hot pixels are removed automatically and the holes
  interpolated; sensitivity falls over the mission and is corrected with a model.
- **Key line:** "AIA level 1 images have been corrected for hot-pixels (commonly referred to as
  "spikes")"; "this automated hot-pixel removal process may result in unwanted removal of bright points
  which may be physically meaningful." "The sensitivity of the AIA channels degrade over time"; causes
  include "deposition of organic molecules from the telescope structure onto the optical elements".
- **Artists who used it:** Semiconductor's *Brilliant Noise* kept the noise (see `survey/theory.md`).
- **Pitch use:** Re-spike: show only what the pipeline removed, a sky of discarded bright points over 16
  years. Or show the degradation correction as an invisible hand that brightens the Sun each year.
- **Sources:** [Re-spiking](https://aiapy.readthedocs.io/en/stable/generated/gallery/replace_hot_pixels.html); [Degradation](https://aiapy.readthedocs.io/en/stable/generated/gallery/instrument_degradation.html).

### Janet Vertesi, *Seeing Like a Rover* (2015); Smith et al., "Aesthetics and Astronomy" (2011)
- **The idea:** Vertesi's ethnography of the Mars rover team shows mission images made by people
  negotiating what to photograph and how to process it. Smith et al. surveyed APOD users and focus
  groups and found experts and non-experts read space images differently.
- **Key line:** Vertesi (publisher's description): "Every photograph that the Rovers take, she shows, must
  be processed, manipulated, and interpreted"; "every image taken by the Mars Rovers is not merely a
  picture of Mars." Smith et al.: "nonexperts are more likely to focus, especially initially, on the
  aesthetic or emotional values of the images." (*Science Communication* 33(2):201–238.)
- **Artists who used it:** None found.
- **Pitch use:** SolarSight's multi-annotator outlines are team-made images. Show one filament with its
  MAGFiLO annotators' disagreeing outlines and the model's guess, captioned as a negotiation, not an error. For the
  public, lead with feeling, then give scale and caption.
- **Sources:** [UChicago Press](https://press.uchicago.edu/ucp/books/book/chicago/S/bo18295743.html); [Crossref, Smith et al.](https://api.crossref.org/works/10.1177/1075547010379579).

### Machine learning as image-maker: Medeiros et al., PRIMO and the M87 black hole (2023)
- **The idea:** A learned prior, trained on simulations, sharpened the first Event Horizon Telescope
  image: the ring got thinner because the algorithm learned what black holes look like in simulation.
- **Key line:** PRIMO "uses high-fidelity simulations of accreting black holes as a training set"; the
  ring has "a fractional width that is at least a factor of two smaller than previously reported."
  (*ApJ Letters*, 2023, doi:10.3847/2041-8213/acc32d.) Samsung phones adding learned Moon detail (2023)
  is the consumer version **[unverified: source not reachable]**.
- **Artists who used it:** Akten's *Learning to See* (see `survey/contemporary.md`).
- **Pitch use:** The U-Net is a learned prior too. Run it on what it should not understand (an eclipse
  frame, an HMI magnetogram, a photo of toast) and show what it insists on finding.
- **Sources:** [arXiv:2304.06079](https://arxiv.org/abs/2304.06079).

---

## (c) Irreverent and pop

### Susan Sontag, "Notes on 'Camp'" (1964)
- **The idea:** Camp is a sensibility of artifice and failed seriousness, loved for its excess; not just
  bad art, and best when naive.
- **Key line:** "the essence of Camp is its love of the unnatural: of artifice and exaggeration"
  (preamble); "Nothing in nature can be campy . . ." (7); "Camp sees everything in quotation marks." (10);
  "Pure Camp is always naïve" and "Camp which knows itself to be Camp ("camping") is usually less
  satisfying." (18); "In naïve, or pure, Camp, the essential element is seriousness, a seriousness that
  fails." (23); "it's good because it's awful" (58). (Unofficial online copy; check against *Against
  Interpretation*, 1966.)
- **Artists who used it:** None checked for this survey.
- **Pitch use:** The Sun cannot be camp (note 7), but its PR images can: NASA's "jack-o'-lantern" Sun
  (October 2014) and "smiling" Sun (October 2022) **[unverified: NASA pages moved]**. Note 18 warns that
  deliberate camp falls flat; the camp material is the earnest artefact that fails, such as the U-Net's
  straight-faced segmentation of a face it was never meant to see.
- **Sources:** [online text](https://interglacial.com/~sburke/pub/prose/Susan_Sontag_-_Notes_on_Camp.html).

### Pareidolia: Liu et al. (2014); Wardle et al. (2020, 2022)
- **The idea:** Seeing faces in noise and objects is normal, fast and measurable. Illusory faces briefly
  register like real faces and are read as male by default.
- **Key line:** "Face pareidolia is the illusory perception of non-existent faces"; viewers of pure noise
  "reported seeing faces or letters illusorily 34% and 38% of the time, respectively" (Liu, Li, Feng, Li,
  Tian & Lee, "Seeing Jesus in toast", *Cortex* 53:60–77, 2014; Ig Nobel 2014 **[unverified]**).
  "Illusory faces are initially represented more similarly to real faces than matched objects are", but
  "within ~250 ms" they "become equivalent to ordinary objects" (Wardle, Taubert, Teichmann & Baker,
  *Nature Communications* 11:4518, 2020). "we observed a strong bias to perceive illusory faces as male
  rather than female" (Wardle, Paranjape, Taubert & Baker, *PNAS* 119(5):e2117413119, 2022).
- **Artists who used it:** The Viking 1 "Face on Mars" (25 July 1976), later shown to be "a natural
  looking Martian hill"; DeepDream "falsely detects and then exaggerates features such as eyes and faces"
  (Wikipedia).
- **Pitch use:** Run a stock face detector over every daily frame, 2010–2026, and publish its "faces of
  the Sun" with the false-positive rate, beside the same detector on shuffled pixels (Wickham's line-up;
  see `discourse.md`). The joke carries a lesson about every detector, the U-Net included.
- **Sources:** [Liu 2014](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:24583223%20AND%20SRC:MED&resultType=core&format=json); [Wardle 2020](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/s41467-020-18325-8&resultType=core&format=json); [Wardle 2022](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1073/pnas.2117413119&resultType=core&format=json); [Cydonia](https://en.wikipedia.org/wiki/Cydonia_(Mars)); [Pareidolia](https://en.wikipedia.org/wiki/Pareidolia).

### Humour and science communication: Riesch (2015); Pinto et al. (2015); Yeo et al. (2020)
- **The idea:** Humour is widely used and little tested. The evidence is that it raises engagement for
  people who enjoy humour, not that it teaches.
- **Key line:** Riesch: "barely any research has been published either on the often-assumed beneficial
  learning effects of humour" (*Public Understanding of Science* 24(7):768–775). Pinto, Marçal & Vaz:
  scientists and audiences saw "stand-up comedy has potential for science communication" (*PUS*
  24(7):776–793). Yeo, Su, Cacciatore, McKasy & Qian: "different humor types caused viewers to experience
  different levels of mirth", with "need for humor" moderating engagement (*Science Communication*
  42(4):481–507).
- **Artists who used it:** See `history/popular-and-viral.md` for solar faces and pop.
- **Pitch use:** Humour is the door; put a real fact behind it. Expect it to work for some viewers and
  irritate others; if the piece goes online, test a funny caption against a plain one.
- **Sources:** [Riesch](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1177/0963662514546299&resultType=core&format=json); [Pinto](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1177/0963662513511175&resultType=core&format=json); [Yeo (Crossref)](https://api.crossref.org/works/10.1177/1075547020942512).

---

## Synthesis

- **The forbidden look is the strongest edge because the data already contains it.** La Rochefoucauld,
  Bataille and Burke agree the Sun cannot be held in a steady gaze. SDO holds it for us and degrades
  doing so. A piece about the instrument's damage earns the dark theme without asking anyone to stare.
- **Two suns, two image states.** Bataille's beautiful unlooked-at Sun and ugly scrutinised Sun map onto
  the colour-tabled public image and the raw, spiked, saturated record. A simple, rigorous diptych.
- **The black sun is a coronal hole.** Nerval and Kristeva give melancholy a solar emblem; coronal holes
  give it a physical referent and the project's own masks.
- **Indifference beats spectacle.** "The sun shone / As it had to": show flares and failures at true,
  small scale against an ordinary day.
- **Capture is the apparatus theme.** *Victory over the Sun* and Plato's cave are ready frames for
  segmentation and labelling as authorship; the colour tables and despiking are the concrete evidence.
- **Disagreement is honest content.** Annotators disagree; stellar models disagree on Earth's fate; the
  Brussels *Icarus* has no secure painter. Showing disagreement is more credible than one answer.
- **The joke needs a control.** Pareidolia is fast and male-biased; humour's teaching value is unproven.
  Pair the gag with its null (shuffled data, false-positive rate) so the viewer leaves knowing something.
- **Camp needs sincerity.** Deliberate camp is "less satisfying"; the model's earnest misreading is
  funnier than a designer's wink.

## Guardrails

- **Apparatus critique goes wrong** when it implies fakery. Colour tables and despiking are documented,
  reasonable choices; present them as choices, or the piece feeds conspiracy readings. Credit people
  (Schrijver, the annotators) rather than sneering at "NASA".
- **Dark themes go wrong** when gratuitous or cruel. Take Bataille's ideas, not his imagery or politics.
  Do not aestheticise depression or imply a diagnosis. Do not sensationalise the Sun's death: say ~5.4
  Gyr to the end of the main sequence, ~1 Gyr to a 10 per cent brighter Sun, and that models disagree
  on Earth's fate. Keep medical claims exact and do not repeat the Galileo myth.
- **Irreverent work goes wrong** when it punches down (mocking annotators), when the joke replaces the
  data, or when it turns kitsch by accident: orange glow, lens flares, sunset gradients and "cosmic"
  particles with no data behind them. Named or captioned pareidolia faces will skew male (Wardle 2022).
- **Eye safety, for anything involving real sunlight (NASA guidance unless stated):**
  1. Never invite a viewer to look at the Sun. Screens and prints of SDO imagery are safe; sunlight is not.
  2. Direct viewing needs a viewer meeting ISO 12312-2; ordinary sunglasses are not a substitute.
  3. No camera, binoculars or telescope without "a special-purpose solar filter secured over the front of
     the optics", and never eclipse glasses behind optics.
  4. Prefer projection with the Sun behind the viewer: "Do NOT look at the Sun through the pinhole!"
  5. Lens-concentrated sunlight is a fire and eye hazard: supervised, enclosed and risk-assessed, or not
     at all (researcher's judgement).
  6. The only naked-eye exception is the brief total phase of a total eclipse; do not generalise it.
