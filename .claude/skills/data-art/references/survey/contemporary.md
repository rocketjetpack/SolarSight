# Contemporary data artists, information designers and generative artists (as of November 2026)

Part of the data-art survey (see `../survey.md`). About 55 people, studios and prize winners,
checked against primary sources where possible. Partway through, the shared search budget ran
out; after that only specific primary URLs were fetched.
- **[PK]** = from the researcher's prior knowledge, not re-checked. Likely but unconfirmed.
- Where no 2023–26 work could be confirmed, it says so.
- Quotes are exact unless marked as paraphrase.

---

## 1. Data humanism and hand-made data

### Giorgia Lupi (Pentagram partner since 2019)
- **Active.** NYT visual op-ed *1,374 Days: My Life with Long Covid* (2024) won the
  Compasso d'Oro in 2025. 2025 identity for Triennale Milano's *Inequalities*, built on
  "ugly data". First solo show *Data Humanism / L'umanesimo dei dati*, Gallerie d'Italia,
  Vicenza, 29 Apr–2 Aug 2026 (https://pentagram.com/work/giorgia-lupi-data-humanism-at-gallerie-d-italia).
  NYT visual essay *In Defense of the Detour*, 27 Sept 2026 per URL
  (https://www.pentagram.com/work/in-defense-of-the-detour).
- **Method:** pencil sketches first, then custom glyph systems with elaborate legends, then
  digital production.
- **Signature:** dense, delicate glyph fields that need a legend; colour carries categories.
- **Thinking:** "It's always a fragment of a story — filtered, shaped and often
  incomplete... Understanding the human choices behind it is as important as understanding
  the numbers themselves" (https://www.dezeen.com/2025/08/19/dezeen-awards-judge-giorgia-lupi-five-projects/).
  In the 2026 essay she calls generic AI imagery "visual elevator music", cites a 2025 study
  where hundreds of prompts collapsed into twelve visual motifs, and says her team uses AI
  only after the creative work, for implementation.
- **Works:** *Dear Data* (with Posavec), *1,374 Days*, *Plastic Air*.
- **Lesson:** put the human decisions inside the work: which wavelength, which threshold,
  which model. Present the data as a fragment, not the truth.

### Stefanie Posavec, and the Dear Data method
- **Dear Data:** for a year (2014–15 [PK]) Lupi in New York and Posavec in London each picked
  a weekly theme, logged their own data by hand, and drew it on a postcard with the legend on
  the back. 104 cards and sketchbooks are in MoMA's collection
  (https://www.stefanieposavec.com/projects/dear-data).
- **Method in steps:** fixed format (postcard) → fixed rhythm (weekly) → new theme each time
  → collect by hand → find what is interesting → invent a new visual language → write the
  legend. Lupi: "This analogue approach emphasised the personal and human aspects of data."
- **Recent:** V&A Storehouse; art direction of charts for Greta Thunberg's *The Climate
  Book*. Aims for "intuitive, human-scaled and accessible" information experiences
  (https://www.stefanieposavec.com/). No specific 2023–26 project confirmed.
- **Lesson:** hard constraints (one format, one rhythm, a new encoding each time) push
  invention. The legend is part of the art.

### Nicholas Felton
- Feltron Annual Reports (2005–2014) set the standard for personal-data design. Nothing after
  2014 listed (https://feltron.com/). **No 2023–26 activity confirmed.**
- **Lesson:** a consistent yearly format makes comparison across editions into content. An
  annual "solar report" per cycle year would work the same way.

### Federica Fragapane
- **Active.** *Shapes of Inequalities*, Triennale Milano, 13 May–9 Nov 2025: 16
  visualizations across ten aspects of inequality (https://triennale.org/en/events/shapes-inequalities).
- **Method:** months of research with heavy source checking; paper sketches before building
  (https://medium.com/nightingale/federica-fragapane-on-visualizing-theatre-childrens-books-and-more-bcb9b5174b21).
  Geometric charts for decision-makers; organic forms for data with "a living presence".
  Muted reds, soft greens, cloudy purples.
- **Thinking:** "data itself is not a neutral entity dropped from above". "Working with care
  on the aesthetics of my works is a way to invite people in"
  (https://www.designboom.com/design/data-federica-fragapane-soft-forms-hard-facts-inequalities-shapes-triennale-milano-interview-06-08-2025/).
- **Lesson:** match form vocabulary to how alive the data is. Active regions are living,
  changing structures; organic forms are justified. Aesthetic care invites slow reading.

### Nadieh Bremer (Visual Cinnamon), a former astronomer
- **Recent:** GitHub contributor network (Jan 2025, https://www.visualcinnamon.com/2025/01/github-top-contributor-network/);
  live-coding talk at WebExpo 2025 (https://webexpo.net/blog/from-a-blank-screen-to-birth-rhythms-nadieh-bremer-live-codes-a-radial-story/).
- **Tools:** Python (astroquery) to fetch, R to clean, d3.js on canvas to render,
  canvas-sketch for hot reload, Affinity Designer for final layout.
- **Hubble sky map process** (https://www.visualcinnamon.com/2020/04/designing-the-hubble-skymap/):
  1. About 40 hours went into data gathering, cleaning, analysis and research before she
     proposed visuals.
  2. Fixed errors (start times after end times) and normalised ~275 messy target classes.
  3. Simple plots per variable, then small multiples by instrument.
  4. Chose two of four candidate ideas.
  5. Moved from Aitoff to a two-hemisphere stereographic projection: "Perhaps it would be
     better if the visual looked more like the way we humans see the night sky?"
  6. Unit bug, mixing right ascension in hours and degrees: "I plotted the 550,000+ HST
     observations on the map and immediately saw that I had done something completely
     wrong!"
  7. Palettes and blend modes failed until stars and observations separated. "It would be
     such a shame to not utilize color in the main visual."
  8. Mini-maps and zoom views cut after client feedback.
- **WebExpo 2025:** "I don't want to look at what available charts Excel has. I want to
  think about the data and the goals." Rejects zero as baseline when meaningless, uses the
  mean. Dropped a gradient: "I wasn't liking how smooth this looked." Demo under an hour;
  original project about 25 hours including dead ends.
- **Signature:** radial layouts, fine curved lines, glowing colour on dark grounds, layered
  annotation.
- **Lesson:** budget heavily for data plumbing. Choose a coordinate frame the viewer reads
  intuitively (helioprojective disk vs Carrington map is exactly this). Keep raw data
  visible over any smoothing.

### Valentina D'Efilippo
- **Not verified** (site would not load). [PK] *Poppy Field* (2014, WWI deaths);
  *OddityViz* (2016, Bowie's "Space Oddity" as ten data-engraved records).
- **Lesson:** decompose one event into several synchronized data portraits (e.g. one
  X-class flare).

### Mona Chalabi
- **Active.** 2023 Pulitzer for Illustrated Reporting, *9 Ways to Imagine Jeff Bezos' Wealth*
  (https://www.pulitzer.org/winners/mona-chalabi-contributor-new-york-times). Book *Ten
  Lives* (The Nation Q&A, 10 Nov 2026: https://www.thenation.com/?p=613574).
- **Method:** computed graphics underneath, drawn over by hand; she will "digitally alter
  all of my hands-on illustrations to line up pixel-for-pixel with the computer-generated
  graphics" (https://www.dezeen.com/2023/11/16/mona-chalabi-pulitzer-prize-winner/).
- **Thinking:** "Including these wobbly lines, the idea is that you see that the underlying
  data is imprecise." "I try to produce journalism where I'm explaining my methods to you."
- **Lesson:** accuracy and visible uncertainty coexist. Hand-like boundary wobble could
  encode segmentation confidence.

### Shirley Wu
- **Active.** Co-author of *Data Sketches*; *hong kong artists, women* (M+, 2020, WebGL);
  2023 installation *Untitled (we still land, home)*: calligraphy ink pumped by an
  Arduino-driven peristaltic pump onto fabric moved by a fan; each drop a group of Chinese
  arrivals in the US, 1850–present, with missing years and unreported ports part of the
  piece. Residency show at MIDORI.so, Tokyo, Sept 2025, silkscreen on washi
  (https://newsletter.shirleywu.studio/archive/2025-05-solo-show).
- **Thinking:** "I am fascinated by the tension between the precise and imprecise." "the
  very way we collect our data forces it into discrete rows and columns."
- **Lesson:** gaps (SDO eclipse seasons, calibration outages) can be content. Physical
  imprecision gives back what screen precision strips out.

### Laurie Frick
- Site live, "Artist, handbuilt patterns" (https://www.lauriefrick.com/). Recent work not
  verified. [PK] Hand-built patterns from her own sleep, walking, mood data.
- **Lesson:** data as texture and pattern instead of chart.

### Domestic Data Streamers (Barcelona)
- **Active.** *Synthetic Memories* (2022/23–): interviews become prompts for generative
  models that rebuild unphotographed memories, used in dementia reminiscence therapy and with
  refugee communities, with ethics protocols. *Citizens' Office of Synthetic Memories*,
  Design Hub Barcelona, 2024 (https://domesticstreamers.com/projects/synthetic-memories/).
- **Lesson:** generative AI is defensible when it serves a clear human purpose and the
  process is open about itself.

---

## 2. Information design studios and people

### Moritz Stefaner (Truth & Beauty)
- **Active.** Climate–Conflict–Vulnerability Index for the German Federal Foreign Office
  (2022–26); *State of Neuroscience 2025*; *A Hidden Infrastructure* (fungal networks, 2026);
  IEEE VIS 2025 VISCOMM keynote; co-hosted Data Stories 2012–2023
  (https://truth-and-beauty.net/about).
- **Thinking:** "making complex, large-scale data legible, intriguing, actionable — and, at
  its best, beautiful." Calls solargraphs "data-less, autographic visualizations" (see
  `science-and-solar.md`).
- **Works:** [PK] OECD Better Life Index (flower glyphs), Selfiecity.
- **Lesson:** beauty serves legibility; a glyph can be one record and an object you want.

### Accurat (Milan/Brooklyn)
- Now "The Data-Native Design Company" (https://www.accurat.it/). No dated 2023–26 projects.

### Periscopic
- "Do good with data" (https://periscopic.com/). Activity not verified. [PK] *U.S. Gun
  Deaths* (2013), "stolen years" as arcs cut short.
- **Lesson:** the framing metaphor is a mapping choice with moral weight.

### Pitch Interactive
- Site live, © 2025, no dated work since 2022 (https://pitchinteractive.com/). [PK] *Out of
  Sight, Out of Mind* (2013, drone strikes).
- **Lesson:** animated accumulation gives scale emotional weight.

### Stamen
- "We design from data, and not the other way around" (https://stamen.com/). [PK] Watercolor
  and Toner tiles moved to Stadia Maps in 2023.
- **Lesson:** algorithmic texture (Watercolor's procedural washes) can make computed data
  feel hand-made.

### Kim Albrecht
- **Active.** Professor of Information Design, Folkwang University, since 2025. *Artificial
  Worldviews* maps ChatGPT's knowledge base (BBAW, Jan 2025); *Lost Science* with Nature
  (2025–26); co-organised *Data | Art* at Harvard (June 2025); IEEE VIS 2025 Arts keynote;
  talk "Data Visualization as Abstract Realism" (Bonn, Dec 2025).
- **Thinking:** "Data doesn't merely describe our world—it shapes it." "Representation
  methods profoundly matter" (https://kimalbrecht.com/about/).
- **Lesson:** visualizing the U-Net's internal representations follows directly: make the
  machine's way of seeing the subject.

### Ed Hawkins (University of Reading)
- **Active.** Warming stripes (2018); climate spiral (2016 [PK]). Global stripes gained a
  dark-red 2025 stripe (https://www.reading.ac.uk/news/2026/University-News/2025s-dark-red-stripe-represents-Earths-third-warmest-year).
  Stripes extended to ocean and atmosphere layers (BAMS 2025). Regional stripes, Earth Day
  2026.
- **Data:** Met Office global temperature, 1850–2025.
- **Method:** one variable, one diverging blue–red scale, one bar per year, no axes, no
  labels.
- **Thinking:** "I wanted to communicate temperature changes in a way that was simple and
  intuitive…" (via https://en.wikipedia.org/wiki/Warming_stripes). (A widely repeated quote
  about not needing the numbers was not found on that page and has been removed.) The BAMS
  paper admits the stripes break many conventions. A *Risk Analysis* paper ("Know Your Stripes?") tests how
  people read them; findings not seen.
- **Lesson:** ruthless reduction can make an icon. Solar-cycle stripes of coronal-hole area
  per Carrington rotation are an obvious candidate.

### Eric Fischer
- Not verified. [PK] *Locals and Tourists* (2010); dot maps; tippecanoe.
- **Lesson:** millions of points with one binary colour encoding become luminous texture.

### John Nelson (Esri)
- **Very active.** *Adventures in Mapping*, Oct–Nov 2026: animated "silky" wind map,
  illuminated (Tanaka) contours, vintage hillshade, glow/shadow labels, AI-textured basemaps
  (https://adventuresinmapping.com/). [PK] "firefly" glow cartography.
- **Lesson:** glow, illuminated contours and hand-drawn shading carry over to drawing CH/AR
  outlines on EUV imagery.

---

## 3. Immersive work and the sublime at scale

### Refik Anadol
- **DATALAND was scheduled to open 20 June 2026** (per an article of 18 June) in Gehry's
  The Grand LA: 25,000 sq ft, five galleries,
  co-founded with Efsun Erkılıç. Opening show *Machine Dreams: Rainforest* to 31 Jan 2027.
  For-profit, tickets from $49. Wristbands feed heart rate into the work; scents with
  L'Oréal Luxe. "This is a laboratory of imagination... Can the artwork feel us back?"
  (https://www.theartnewspaper.com/2026/06/18/refik-anadol-dataland-opens-los-angeles;
  https://www.arup.com/news/dataland-the-worlds-first-museum-of-ai-arts-opens-june-20-2026/).
- **Data-painting pipeline** (WIPO Magazine, Dec 2024,
  https://www.wipo.int/en/web/wipo-magazine/articles/painting-with-data-how-media-artist-refik-anadol-creates-art-using-generative-ai-67301):
  months of data collection and curation → training the studio's own models → tuning so the
  AI "dreams intentionally" (a "camera in the mind of a machine" that "stores the
  information in 10 to 24 dimensions") → rendering to LED wall, room, façade or sculpture.
  "many more failures than successes"; human–machine balance "about 50–50".
- **Large Nature Model:** "more than half a billion" open-source images, "ethically
  harnessed" (his claims, not verified). Coined "data painting" in 2008 per himself;
  "a 'thinking brush'" (https://domusweb.it/en/art/2026/01/13/refik-anadol-pioneer-of-ai-art-interview.html).
- **Criticism:** [PK, wording unverified] Jerry Saltz's "glorified lava lamp" jab at
  *Unsupervised* (MoMA 2022–23) sums up the complaint that the data disappears into fluid
  spectacle.
- **Lesson:** scale and fluid motion produce awe. But if a latent walk through AIA no longer
  reads as the Sun, you've made a screensaver.

### Ryoji Ikeda
- **Very active 2025–26:** *data-verse* at the High Museum, Atlanta (2025); *ACC Focus*,
  Gwangju, new works *data.flux (n˚2)*, *data.gram (n˚8)*
  (https://www.e-flux.com/announcements/6784039/ryoji-ikeda); *data-cosm [n°1]*, 180 Studios,
  London, Oct 2025–Feb 2026.
- **Data:** open scientific datasets from subatomic to cosmic; part of *data-verse* "did
  come from [CERN's] data and also their aesthetic".
- **Method:** a composer's approach; master score as a spreadsheet; programmers; monochrome,
  very fast frame rates, sine waves, white noise.
- **Thinking:** "I'm basically a composer, so my job is to compose something"
  (https://factmag.com/2023/04/13/ryoji-ikeda-interview). *datamatics* defines beauty as
  "rationality, precision, simplicity, elegance, delicacy" and the sublime as "infinity;
  infinitesimal, immensity, indescribable, ineffable."
- **Lesson:** treat the archive (cadence, 4096² pixels, many wavelengths) as a score.
  Precision plus reduction can be sublime without colour.

### teamLab
- Phenomena Abu Dhabi opened 18 Apr 2025, 17,000 m²
  (https://www.theartnewspaper.com/2025/04/16/teamlab-vast-interactive-art-museum-opens-abu-dhabi).
  Real-time, interactive, **not data-driven**; included for scale.
- **Lesson:** bodies perturbing a live system create presence. Risk: spectacle without
  referent.

### Quayola
- *Remains*: scanned landscapes as point clouds; the apparatus "only records points" and
  its errors become the aesthetic (https://www.meer.com/fr/37442-vestiges). 2023–26 not
  verified.
- **Lesson:** instrument artefacts as subject: EUV saturation, bleeding, diffraction.

### Universal Everything (Matt Pyke)
- **Active.** *Future You: Code and Soul*, 798CUBE Beijing (2025); Hyundai Motorstudio
  Beijing (2025–26). "the tension between abstract and figurative, digital lifeforms."
- **Lesson:** body-like motion makes abstract systems relatable.

### United Visual Artists (Matt Clark)
- **Active.** *Seven Suns* (Barcelona, 2026): mirrored kinetic elements whose motion is
  "closer to natural cycles: gradual, uneven, ongoing" (https://www.uva.co.uk/features/seven-suns).
  Massive Attack tour visuals 2024–26; *Aether*, Riyadh, 2024.
- **Lesson:** solar rhythm without literal solar imagery.

### Thijs Biersteker
- Works with named scientists: *Memories of the Melted* (glaciologists Heïdi Sevestre,
  Matthias Huss), *Voice of Nature* (TU Delft), *Econario* (NHM London), *Fungal Faculty*
  (VU Amsterdam). New *Voice of Nature* due at Museum Arnhem, June 2027
  (https://www.thijsbiersteker.com/).
- **Lesson:** credit the scientists within the piece.

### Studio DRIFT
- *Franchise Freedom* (2017–): 1,000 drones driven by a starling-murmuration algorithm;
  LACMA gala, April 2026 (https://hypebeast.com/de/2026/4/drift-franchise-freedom-drone-lacma-david-geffen).
- **Lesson:** agent-based behaviour reads as natural; suits plasma-like motion.

---

## 4. Machine learning and latent-space art

### Memo Akten, *Learning to See* (2017–): the key precedent for SolarSight
- From the SIGGRAPH 2019 paper (Akten, Fiebrink, Grierson, https://arxiv.org/abs/2003.00902):
  - pix2pix-based; the generator is a U-Net [PK].
  - Training pairs made on the fly: each input is generated from its full-resolution target
    (scaled 100–130%, random crop, grayscale, downscaled 24× with area filtering and upscaled
    back with cubic filtering, random brightness ±20%, contrast ±15%); the target stays the
    ground truth.
  - 500,000 iterations at batch size 4; each model trained on 5,000–10,000 images (waves,
    fire, clouds, flowers, Hubble).
  - At inference, a live camera on everyday objects goes through the same degradation; the
    network "learns to reconstruct realistic-looking images from what are very blurry,
    abstract, gray input images."
  - Framed as a "visual instrument" with "meaningful human control", played live.
- **Thinking:** "But it can only see through the filter of what it already knows... Because
  we too, see things not as they are, but as we are" (https://www.memo.tv/works/learning-to-see/).
- **Recent:** *Superradiance* (2024, with Katie Peyton Hofstadter), 12-minute multi-screen
  work with ComfyUI, ControlNet, IP-Adapter, AnimateDiff, PyTorch, OpenCV; Outernet London
  2025 (https://www.memo.tv/works/superradiance/).
- **Lesson:** "what the network expects" can be the content. Show input and output side by
  side.

### Anna Ridler
- **Very active.** V&A acquired *Myriad (Tulips)* (2018) in 2025; *Every Single Iris on the
  Internet* (2025) "hunts ghosts" in LAION-5B; *Every Iris* (2025–26) handwritten in pencil;
  *Time Blooms*, Buk Seoul Museum of Art, 2025; ABS Digital Artist of the Year 2025; *A
  Perfect Language of Images*, Oxford, 2026 (https://annaridler.com/).
- **Method:** photographs and labels her own datasets by hand ("thousands of hand-labeled
  photographs" of tulips) and trains on them.
- **Thinking:** "the labour that is visible is that of categorisation"; "the resulting
  errors or assumptions that are made are mine and mine alone"
  (https://annaridler.com/myriad-tulips).
- **Lesson:** segmentation masks are labels, and labelling is authorship. Exhibit the
  labelling decisions.

### Mario Klingemann
- *Botto* (decentralised AI artist curated by community vote, 2021– [PK]) showed *The Art
  of Collective Minds*, Lisbon, 2025, including "a technical log of Botto's reasoning through
  a collaboration with Mario Klingemann via Claude" (https://botto.com/cv). His own 2023–26
  solo work not verified.
- **Lesson:** showing the system's reasoning trace is a current move.

### Sougwen Chung
- **Active.** *Spectral* (WEF Davos, Jan 2025): EEG drives robots trained on Chung's past
  strokes. "My alpha state drives the robot's behavior, translating an internal experience
  into tangible, spatial gestures"
  (https://www.technologyreview.com/2025/02/17/1111387/ai-sougwen-chung-art-robots-collaboration/).
- **Lesson:** training on your own data makes a feedback loop, not an extraction.

### Holly Herndon & Mat Dryhurst
- *The Call* (Serpentine North, Oct 2024–Feb 2025): 15 UK choirs sang a songbook; the
  recordings trained the models under an experimental data trust
  (https://www.serpentinegalleries.org/whats-on/holly-herndon-mat-dryhurst-the-call/).
- Herndon: "showing the training data as art-making itself." Dryhurst: "provide
  infrastructure – an open protocol – for others to use going forward"
  (https://www.artbasel.com/stories/ai-holly-herndon-mat-dryhurst-data-training-art-making).
- **Lesson:** provenance and governance can be the artwork. NASA's open SDO archive gives a
  clean provenance story.

### Tega Brain
- **Active.** *Solar Protocol* (with Alex Nathanson, Benedetta Piantella): solar-powered web
  servers routing traffic to whichever has the most sunlight (https://solarprotocol.net/).
  S+T+ARTS nomination 2024; Bildmuseet, Umeå, 2026.
- **Lesson:** the Sun as active agent and energy source, not just image.

### Helena Sarin
- Small GANs on her own drawings (100–2,000 images); "potteryGAN" ceramics since 2024.
- **Lesson:** small, owned datasets give a distinctive, defensible look.

### Kyle McDonald
- **Active.** *Study for Self Portrait* (2024); *Transformirror* (KIKK 2024); South Pacific
  fieldwork on *te lapa* light flashes, 2025 (https://kylemcdonald.net/).
- **Lesson:** the tool itself can be the work.

---

## 5. Generative and algorithmic artists

### Tyler Hobbs (the richest process writing in the field: https://www.tylerxhobbs.com/words)
- ***Flow Fields*** (https://tylerxhobbs.com/words/flow-fields): grid of angles larger than
  the canvas, cells ~0.5% of width. Distort the angles; "Don't just use Perlin noise and call
  it a day." Step 0.1–0.5% of width along the nearest angle. Short curves look furry; "Long
  curves are more fluid." Seed starts on a grid, at random, or by circle packing. Stop a
  curve when too close to others. Continuous distortions look organic; discontinuous ones
  look sculpted.
- ***Probability Distributions***: uniform is "static" and clumps more than expected;
  Gaussian is his most used (bound the tails); power law gives many small and few large.
- ***Working with Color***: "RGB is for machines, HSB is for artists." Jitter hue while
  holding saturation and brightness. Weight palettes (70/20/10). Shift weights across the
  canvas; switch palettes by region.
- ***Color Arrangement***: colour by position; children inherit parent colours; large
  warm/cool zones. "squint your eyes and see how much of that structure remains visible."
- ***Systematic Approaches***: "The algorithmic artist needs to craft a specific probability
  distribution in order to get the right kinds of random numbers." "Early versions of an
  algorithm are often filled with simple, strict decisions," later loosened.
- ***Incomplete Control*** (2021): "the creator must, at least partially, give up control."
- ***On Sketching*** (2023): sketch privately and cheaply, "sort the duds from the ideas with
  promise", revisit old sketches months later.
- ***Direction, Reaction, and Messy Ideas*** (2025): a *direction* phase (writing rules) and
  a *reaction* phase (responding and curating). "Simple directives attempt to approximate
  the edges of a rich, messy idea." *Day Gardens*: ~40,000 outputs generated, 50 kept.
  Reaction "can even be the most important phase."
- **Works:** *Fidenza* (2021), *QQL* (2022 [PK]), *Day Gardens* (2025).
- **Lesson:** explicit rules, huge numbers of outputs, ruthless curation; design the
  distributions and palette weights on purpose.

### Zach Lieberman
- **Active.** Daily sketches since 2016; *10 Years of Daily Sketches*, Nguyen Wahed, London,
  Jan 2026. Leads Future Sketches at MIT Media Lab; co-created openFrameworks.
- **Thinking:** "It's an artwork of adjustment. You're sitting there with the screen
  adjusting things, noodling." "Going to the extremes teaches you what the essence of
  something is." "saying something is done feels really limiting"
  (https://layer.com/artists/zach-lieberman/interview).
- **Lesson:** push parameters to extremes to find the essence, then dial back.

### Marius Watz
- Not verified. [PK] Generator.x founder (2005); plotter work.
- **Lesson:** hard-edged parametric form with very little colour.

### Anders Hoff (inconvergent)
- "complex behaviour arising from simple rules"; own system in Common Lisp; AxiDraw plots
  with "their own little oddities and artefacts"
  (https://inconvergent.net/mechanical-plotter-drawings).
- **Lesson:** simple local rules (growth, repulsion) suit coronal loop structures.

### Matt DesLauriers
- **Active.** *Meridian* (2021); *Sierra* (2024, with screen printing). "The plotter took me
  back to the basics of a line and a limited color palette"
  (https://www.rightclicksave.com/article/the-interview-matt-deslauriers-generative-art).
  Wrote canvas-sketch.
- **Lesson:** two or three inks force stronger structure.

### Dmitri Cherniak
- *Ringers* (2021): 1,000 outputs of string around pegs. [PK] *Ringers #109* sold for ~$6.2M
  (2023).
- **Lesson:** one tightly constrained idea, explored exhaustively.

### Kjetil Golid
- Generated Space, ~100 sketches (https://generated.space/). [PK] *Archetype* (2021).
- **Lesson:** many small, rigorous systems instead of one large one.

### Inigo Quilez
- SDF and raymarching articles (https://iquilezles.org/articles/raymarchingdf), *Painting a
  Landscape with Mathematics*; [PK] co-created Shadertoy.
- **Lesson:** analytic shaders render volumetric structure in real time.

### Robert Hodgin
- ***Sol*** (2015), a direct solar precedent: real-time sun inspired by a 4K SDO video.
  GLSL noise layers form the surface; unseen particles circling the equator decide where
  sunspots appear; "If any two particles gets close enough together they are joined by flare
  geometry" (https://roberthodgin.com/project/sol).
- *Dust* (2026) pipeline: Midjourney → Apple Depth Pro → POP fluid solver → bokeh renderer →
  OpenCV optical flow (https://roberthodgin.com/project/dust).
- **Lesson:** hidden systems can drive visible structure. Counterexample: *Sol* simulates
  the Sun; SolarSight can be the data itself.

### Long-form platforms
- Art Blocks active in 2026 (Jeff Davis, Takens Theorem, William Mapan, Emily Xie, Harvey
  Rayner) (https://www.artblocks.io/). fxhash unreachable, status unverified.
- Hobbs, *The Rise of Long-Form Generative Art*: the artist cannot cherry-pick, so the
  algorithm itself must be the art.

---

## 6. Critical data art

### Mimi Ọnụọha
- **Active.** *The Library of Missing Datasets* (2016–); *What Is Missing Is Still There*
  (Columbus, 2025); *Soft Zeros*, Vienna Secession, Nov 2025–2026, with the film *Ground
  Truths* (2025) (https://secession.at/ausstellung_mimi_onuoha_EN).
- **Lesson:** what SDO cannot see (far side, poles at grazing angles) is data too.

### Forensic Architecture
- **Golden Nica 2026, Interactive Art+**, *A Cartography of Genocide*
  (https://www.vienna.at/ars-electronica-prix-an-arbeiten-ueber-aktuelle-konflikte/10270547).
- **Lesson:** rigor in the evidence chain is itself an aesthetic.

### Joana Moll
- *CO2GLE* (2015); *Carbolytics* (2021–22) estimated ~11,442 tCO₂/month from ad-tracking
  cookies (https://www.iapp.org/news/a/carbolytics-measuring-the-carbon-cost-of-browsing-cookies).
- **Lesson:** account for the energy cost of your own compute.

### Heather Dewey-Hagborg
- *Hybrid: an Interspecies Opera* (2023). [PK] *Stranger Visions* (faces from found DNA).
- **Lesson:** turning data into a "portrait" is never neutral.

### Stephanie Dinkins
- First LG Guggenheim Award (2023)
  (https://www.theartnewspaper.com/2023/05/18/pioneering-ai-artist-wins-inaugural-100000-award-from-new-yorks-guggenheim-and-lg).
  *Not the Only One*: an AI trained on three generations of family oral history.
- **Lesson:** a small, community-owned training corpus.

---

## 7. Sonification and physicalization (sonification is out of scope; kept for context)

- **Nathalie Miebach:** weather data woven into sculptures that double as scores
  (https://issues.org/sculpting-the-floods-miebach/). One object as chart, sculpture and
  score.
- **Loud Numbers (Duncan Geere & Miriam Quick):** *The Sonification Machine* (2025); first
  Data Sonification Awards 2025 (https://buttondown.com/loudnumbers/archive).
- **Brian Foo:** *Blackout Music* (2025), *Music For Mystics* (2025) (https://brianfoo.com/).
  Map a trajectory through the data to time.
- **Andrea Polli:** not verified; [PK] *Particle Falls*.
- **Luke Jerram, *Helios* (touring 2025–26):** a 7 m glowing Sun at ~1:200 million, imagery
  from ~400,000 photos by astrophotographer Dr Stuart Green (2018–2024) plus NASA
  observations, advised by Prof. Lucie Green; score by Duncan Speakman and Sarah Anderson
  (https://my-helios.org/about/). No source confirms SDO data. "I hope that the artwork will
  inspire awe and wonder" (https://www.euronews.com/culture/2026/06/08/the-sun-and-the-moon-saatchi-gallerys-ambitious-new-summer-show-turns-its-gaze-to-the-sky).
  Also *Mirror Moon* (2026) and *Museum of the Moon*.
  **Lesson:** a 2026 solar piece will be compared with *Helios*; offer what it doesn't: the
  machine's view and the masks.
- **Data physicalization list (Jansen & Dragicevic):** 433 entries (http://dataphys.org/list/).

---

## 8. Prizes 2023–2026 and newer names

- **Prix Ars Electronica.** 2024: Beatie Wolfe, *Smoke and Mirrors* (six decades of methane
  data vs oil-industry ads, https://beatiewolfe.com/smoke-and-mirrors); Diane Cescutti,
  *Nosukaay*. 2025: Oldereid & Kvam, *Requiem for an Exit*; Navab & Willis, *Organism*;
  Paula Gaetano Adi, *Guanaquerx*
  (https://ars.electronica.art/mediaservice/files/2025/07/pa_en-prix-ars-electronica-2025.pdf).
  2026: Forensic Architecture; *What the Record Forgot* (Digital Humanity).
- **S+T+ARTS 2025:** Sarah Ciston, *AI War Cloud Database*; LAS, *Sensing Quantum*
  (https://ars.electronica.art/mediaservice/?p=39624).
- **Lumen Prize.** 2024 Gold: Theresa Reiwer, *Decoding Bias*. **2025 Gold: MORAKANA
  (Tiri Kananuruk & Sebastián Morales), *Cumulus*:** tracks clouds crossing the US–Mexico
  border "via NOAA satellites"; the closest prize-winning analogue to an SDO piece.
  **[unverified: the e-paper screens and 11-minute refresh are not in the cited source]**
  (https://www.creativeboom.com/news/lumen-awards-2025-this-is-what-computational-art-looks-like-when-its-done-right/).
  Also Entangled Others, *self-contained*; Sasha Stiles. 2026 winners not found.
- **Information is Beautiful Awards 2024** (https://www.informationisbeautifulawards.com/news/680-announcing-the-2024-winners):
  Most Beautiful, Mora & Jia, *Is the Love Song Dying?*; Nadezda Andrianova, *World in
  Tangible Fragments*; Katona & Minkó, *Databeads*; Liuhuaying Yang; The Pudding. No 2025
  cycle found.

---

## Synthesis from contemporary practice

### How data artists get from raw data to a finished piece
1. **A question or feeling before any chart.** Lupi starts from what mattered; Fragapane from
   which angles to show; Bremer: "think about the data and the goals." Off-the-shelf chart
   types are explicitly rejected.
2. **Heavy, unglamorous data work.** Bremer spent ~40 hours on data before proposing visuals;
   Anadol's studio curates for months; Fragapane verifies for months. Expect the
   coordinate-frame bug (Bremer's hours vs degrees ≈ helioprojective vs Carrington).
3. **Exploratory plotting for yourself.** Simple plots per variable, then small multiples, to
   find what is surprising.
4. **Cheap, private, divergent sketching.** Hobbs sketches privately so as not to play it
   safe; Lieberman pushes to extremes; Bremer picks two of four ideas.
5. **Building the encoding system (direction).** Explicit rules, distributions, palette
   weights, projection, baseline. Strict first, loosened later.
6. **Reaction and curation.** Hobbs keeps 50 of ~40,000; Akten "plays" the model; Anadol
   reports more failures than successes.
7. **Finishing.** Annotation, legend, typography, physical format. Bremer: "Annotations are
   so undervalued."
8. **Disclosure.** Chalabi explains methods; Ridler exhibits labels; Herndon/Dryhurst
   exhibit governance. The process write-up is increasingly part of the work.

### How they choose mappings, palettes, scale and medium
- **Mappings follow meaning.** Bremer uses the mean as baseline when zero is meaningless.
  Hawkins: one variable, one diverging scale. Fragapane: organic forms for living phenomena.
  For solar data: masks are categorical, EUV intensity is a heavy-tailed field needing a log
  or asinh stretch, activations are high-dimensional. Each needs its own encoding, and they
  must not fight.
- **Palettes are composed, not picked.** Hobbs's weighted HSB palettes and squint test;
  DesLauriers's two or three inks; Ikeda's black and white; Fragapane's muted naturalistic
  tones. [Researcher's inference] SDO's standard false-colour tables are already iconic;
  departing from them is a statement, keeping them signals scientific lineage.
- **Scale is a meaning choice.** *Helios* states its scale; Ikeda and Anadol use
  architecture for the sublime; Dear Data used postcards for intimacy.
- **Medium carries the epistemics.** Wu's runny ink against false precision; Chalabi's hand
  marks over computed graphics; MORAKANA's slow screens [unverified]. The medium should say something
  about the data: the Sun's cadence, the model's uncertainty, the archive's gaps.

### How they iterate and decide it's finished
- Iteration is interleaved, not linear (Hobbs, *Direction, Reaction*).
- **Finished, in practice, means:** structure survives the squint test; raw data is still
  visible beneath smoothing; busy elements that add nothing are cut; strong outputs appear
  that could not have been specified in advance; in series, each piece stands alone.
- Lieberman rejects finality; practitioners close by deadline, format or curation, keeping
  the system open.

### What separates celebrated work from "pretty chart" or "AI slop"
1. **Fidelity to a real referent.** The data must remain identifiably about something.
2. **A conceptual twist on the data's own nature.** Akten: the network "can only see what it
   already knows." Ridler: labelling is authorship. *Cumulus* watches the border for clouds.
3. **Visible human decisions.** Slop hides its decisions; strong work shows them.
4. **Owned or carefully sourced data.** Generic models give generic images ("visual elevator
   music").
5. **Craft in the last 10%.** Annotation, typography, edge quality, the squint test,
   deliberate palette weights.
6. **Rigor that survives scrutiny.** The art world now rewards work that would survive a
   scientist's review.

### Current trends and debates, 2024–2026
- **AI-imagery backlash.** Christie's *Augmented Intelligence* sale (Feb 2025) drew an open
  letter (~3,700–6,500 signatures) calling it "mass theft"; 28 of 34 lots sold
  (https://www.npr.org/2025/02/17/nx-s1-5296911/christies-ai-art-auction-protests). The
  working norm is now: AI art made with the artist's own software or data. DATALAND is the
  lightning rod.
- **Provenance and consent as content.** NASA SDO data is public domain, which makes
  provenance an asset; state it explicitly.
- **Environmental cost.** A small, purpose-trained U-Net is easier to defend than a large
  generative model, and its energy use can be disclosed.
- **Honesty to the data.** Hawkins backs his convention-breaking with peer review; Chalabi
  and Wu show uncertainty and gaps; Ọnụọha makes absence the subject.
- **Physical and slow formats rising.** E-paper, silkscreen and ink, ceramics, woven
  sculpture; pen plotters remain the generative artist's studio tool.
- **Science collaboration credited inside the work** is a sign of seriousness.

### Researcher's implications for the solar piece (inference)
- The richest available concept is Akten's: a U-Net that "can only see what it already
  knows", looking at the Sun. Exhibit activations and masks next to the AIA input.
- Treat masks as Ridler treats labels (authored, contestable), encode their uncertainty as
  Chalabi does, treat the archive's gaps as Wu and Ọnụọha do.
- Compose with Hobbs's discipline and Bremer's data audit.
- Aim for Ikeda-like precision, not Anadol-like fluid. *Helios* already supplies awe at
  scale; the differentiator is the machine's perception and the honesty of the masks.

**Not verified:** 2023–26 activity for Felton, D'Efilippo, Frick, Periscopic, Pitch
Interactive, Fischer, Watz, Quilez, Moll, Polli and Quayola; Klingemann's recent solo work;
Lumen 2026 and IIB 2025 winners; remaining 2026 Golden Nica categories; Anadol's pipeline
tools; Saltz's exact wording.
