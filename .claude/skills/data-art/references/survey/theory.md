# Theory and criticism of data art

Part of the data-art survey (see `../survey.md`). Researched November 2026. Two primary texts
were read in full: Viégas & Wattenberg (2007) and LeWitt (1967). Others are summarised from
the sources linked; where only secondary summaries were available, that is said.

---

## Frameworks

### Viégas & Wattenberg, "Artistic Data Visualization: Beyond Visual Analytics" (HCI International / LNCS, 2007)
([Springer](https://link.springer.com/chapter/10.1007/978-3-540-73257-0_21);
[PDF, read in full](https://webspace.science.uu.nl/~telea001/uploads/VACourse/Viegas07.pdf))
- **Definition:** "artistic visualizations are visualizations of data done by artists with
  the intent of making art."
- **It must rest on real data.** Simon Patterson's diagram-styled works are excluded because
  "there is no underlying mapping between data and image."
- **Beauty is not the test.** A beautiful microscope photograph is not artistic
  visualization, because there is no intent.
- **Main claim:** "Each embodies a forceful point of view… the artworks derive their power
  from the fact that the artists are committing various sins of visual analytics." Of *They
  Rule*: tangled edges make details "illegible", but that "makes readable the density of
  interlinking."
- **On distortion:** "These distortions are not mistakes on the part of the artists." "It
  is generally impossible to create a visualization that is truly neutral."
- **Why the field emerged:** cheap tools (Processing, Flash) and data becoming part of
  everyday cultural debate.

### Lau & Vande Moere, "Towards a Model of Information Aesthetics in Information Visualization" (IV 2007, pp. 87–92)
([dblp](https://dblp1.uni-trier.de/rec/conf/iv/LauM07.html); quoted in
[this blog](https://erraticsemaphore.blogspot.com/2007/11/towards-model-of-information-aesthetics.html))
Two axes:
- **Mapping technique, direct ↔ interpretive.** Direct mapping is "driven by standards
  learnt from visual cognition research". Interpretive mapping involves "subjective
  decisions and stylistic influences".
- **Data focus, intrinsic ↔ extrinsic.** Intrinsic aims to "facilitate insight into data".
  Extrinsic aims to "facilitate the communication of meaning that is related to or
  underlies the dataset", inviting viewers to "invoke personal reflection".
- The space runs from information visualization (direct/intrinsic) through information
  aesthetics to visualization art (interpretive/extrinsic).
- Criticism: Kosara found it one-dimensional; Moritz Stefaner questioned the data-focus
  axis.
- **Use in this skill:** the fidelity contract in `../mapping.md` places each piece on these
  two axes.

### Kosara, "Visualization Criticism – The Missing Link Between Information Visualization and Art" (IV 2007)
([PDF](https://www.mat.ucsb.edu/g.legrady/academic/courses/11w259/Kosara_IV_2007.pdf);
full text not opened, working from secondary summaries)
- A spectrum from **pragmatic** visualization (analysis, insight) to **artistic**
  visualization (communicating a concern, linked to the sublime).
- A visualization must be based on data and produce an image, and be "recognizable as
  such, and not appear to be something else". Decoration must not take precedence over
  data-carrying elements.
- Proposes **criticism**, as practised in art and design, as the bridge. Extended in *IEEE
  CG&A* (2008).

### Lev Manovich, "Data Visualisation as New Abstraction and Anti-Sublime" (SMAC!, 2002)
([manovich.net](https://manovich.net/index.php/projects/data-visualisation-as-new-abstraction-and-anti-sublime);
quotes via [this blog](https://steppedoutofadream.blogspot.com/2011/05/lev-manovich.html); primary PDF not opened)
- Data mapping is "the exact opposite of the Romantic art concerned with the sublime". It
  aims "to map such phenomena into a representation whose scale is comparable to the scales
  of human perception."
- **The key criticism:** "the particular mapping chosen by the artist often is not
  motivated, and as a result the work feels arbitrary." Also: "computer media
  simultaneously makes all these choices appear arbitrary."
- His challenge: "art has the unique license to portray human subjectivity", i.e. how to
  represent the subjective experience of living in a data society.
- **Use in this skill:** the motivated-mapping test is the first item in the critique
  rubric.

### Warren Sack, "Aesthetics of Information Visualization" (in *Context Providers*, Intellect, 2011)
(via secondary summaries, e.g. [NMA seminar](https://nmaseminar.blogspot.com/2011/09/sack-and-manovich-week-5.html))
- Treats Manovich's anti-sublime as only part of the field; argues conceptual art's methods
  fit better than visual art's.
- Links visualization to "that form of political and social production that we call
  bureaucracy". Proposes judging a visualization by what kind of governance it supports,
  not by its surface.

### Giorgia Lupi, "Data Humanism" manifesto (*Print*, 2016 / online 2017; VIS 2017 capstone)
([giorgialupi.com](https://giorgialupi.com/data-humanism-my-manifesto-for-a-new-data-world))
- Shifts: embrace complexity; move beyond standard templates; quantity to quality; "Sneak
  Context In"; imperfection; sketching by hand.
- "Numbers are always placeholders for something else." "Data represents real life."
  "'Data-driven' doesn't mean 'unmistakably true,' and it never did."

### Philip Galanter, "What is Generative Art? Complexity Theory as a Context for Art Theory" (GA2003) and later chapters
- Later definition: generative art is "any art practice in which the artist cedes control
  to a system with functional autonomy"
  ([summary](https://cubiclearn.gitbook.io/dae/dae/dae-lab/generative-art/a-complexity-theory-of-generative-art)).
  The fuller 2003 wording is quoted secondhand.
- Uses Gell-Mann & Lloyd's **effective complexity**, the length of a short description of a
  system's regularities: "Effective complexity can be high only in a region intermediate
  between total order and complete disorder." Generative art splits into highly ordered
  (e.g. Islamic tiling), highly disordered, and complex.
- "Computers did not pave the way for generative art; generative art helped to pave the way
  for computers."

### Mitchell Whitelaw, "Art Against Information: Case Studies in Data Practice" (*Fibreculture* 11, FCJ-067, 2008)
([journal](https://fibreculturejournal.org/fcj-067-art-against-information-case-studies-in-data-practice/);
[blog version](https://teemingvoid.blogspot.com/2007/09/against-information-data-art-critique.html))
- **Data vs information:** information is a formed, contextual message. Data art often
  works to "defer, abstract or undermine information". Data is "always extracted, made or
  constructed, not some kind of autonomous digital object."
- **Four data-figures:** *indexical* (Levin et al., *The Dumpster*; *We Feel Fine*);
  *abject* (Dragulescu's spam work); *data as material*, "Infome" (Jevbratt);
  *anti-content*, "artist's squint" (Salavon; Borevitz's *State of the Union*).

### Jansen, Dragicevic et al., "Opportunities and Challenges for Data Physicalization" (CHI 2015)
- "A physical artifact whose geometry or material properties encode data"
  ([PDF](https://eprints.lancs.ac.uk/id/eprint/72691/1/OA_2015_04_CHI_DataPhys.pdf)). The
  catalogue at http://dataphys.org/list/ has 433 categorized entries. Charles Ross's *Solar
  Burns* planks are a physicalization made by the Sun itself.

### The "data sublime"
- Giles Lane, *The Data Sublime & A Poetics of Data*, traces it through Burke and Kant
  ([Zenodo](https://zenodo.org/records/3668627)).
- A Kantian reading puts the sublime in the viewer's failed attempt to take in the whole
  ([ScienceNorway](https://www.sciencenorway.no/blog-blog-from-numbers-to-graphics-statistics/sublime-visualisations-of-immensely-big-data/1618855)).
- Also Jevbratt (2004) and William Davies, "The Data Sublime" (*New Inquiry*, 2015), not
  read.

### Also relevant (not re-checked this session)
- Johanna Drucker's "capta" argument (DHQ 2011): data is "taken", not "given".
- Tufte's data-ink and "chartjunk" (1983), the standard pragmatic counter-position.
- Rector et al. 2007 and 2017 on astronomical presentation imaging, and Jayanne English,
  "Canvas and Cosmos"; see `science-and-solar.md` and `craft-notes.md`.
- Elizabeth Kessler on Hubble images inheriting the Bierstadt/Moran Romantic sublime
  ([MUSE](https://muse.jhu.edu/article/546281)).

---

## Synthesis from the historical lineage

### What makes data art compelling rather than decorative or merely informative
1. **A motivated mapping.** Manovich's test is the central one: the viewer should feel *why*
   this data takes this form. Minard's band thins because the army is dying. The Maunder
   wings appear only in latitude × time. Nightingale's wedges follow the months. Arbitrary
   colormaps and particle effects fail. For solar data: AIA wavelength as temperature, the
   mask as a model's belief, and activations as what the model attends to are natural
   motivated mappings, if the form respects what each actually is.
2. **A point of view.** Viégas & Wattenberg: power comes from "committing various sins of
   visual analytics" on purpose. Neutrality is impossible; own a perspective.
3. **Two scales of reading.** Knowlton/Harmon, Jordan, *We Feel Fine*, Lombardi: a gestalt
   from far away, one true datum up close. The most frequent device.
4. **Structure with a measured perturbation.** Molnár's 1% disorder, Nees's gradient,
   Galanter's effective complexity. Solar EUV imagery already sits in the complex middle;
   don't push it to either extreme.
5. **The rule as the core.** LeWitt, Reas, Nake, Verostko: write the governing text first.
   It keeps the work coherent, reproducible, and stops endless fiddling.
6. **Honesty about mediation.** *Brilliant Noise*'s unprocessed noise, Carrington's caveat,
   Lombardi's red-versus-arrow confidence coding, Craft's draftsperson.
7. **Time made visible.** Galileo's sequences, Carrington's A→D, Franke's long exposures,
   Ross's year of planks, Whitney's harmonics, *Listening Post*'s movements.
8. **A finished object that stands alone.** Mohr: the work must "dissociate itself from its
   logical content". *Unknown Pleasures* works with zero context.

### The main tensions
- **Fidelity vs expression.** Lau & Vande Moere's direct–interpretive axis. Salavon's
  normalised colour is more satisfying but no longer the true average. Rule of thumb:
  distort along one declared axis only; keep the rest faithful.
- **Legibility vs mystery.** Kosara requires recognisability; Whitelaw praises art that
  defers information. *Unknown Pleasures* is both an icon and meaningless. Choose
  deliberately; consider an optional key (legend, caption, hidden second layer).
- **Rule vs hand.** LeWitt's "perfunctory" execution vs Du Bois, Lupi and Annie Maunder's
  hand-ruled lines, with Verostko's plotter brushes between. An AI's version: a
  rule-generated base plus deliberate, documented curatorial choices.
- **Sublime vs anti-sublime vs intimacy.** Ikeda and the Eameses aim at the overwhelming;
  Manovich defines data viz as anti-sublime; Jordan uses the sublime then cuts it down to
  "the one". The best pieces travel between poles: the Sun's scale, then one pixel or one
  neuron.
- **Spectacle vs critique.** Haacke and Lombardi use plainness and naming; immersion risks
  pleasure without understanding. For a U-Net piece, the critical angle is showing where and
  how the model is wrong.

### Failure modes critics call out
1. Arbitrary mapping (Manovich).
2. Data as decoration: diagram style with no real data (the Patterson exclusion), or
   decoration that "take[s] precedence over the data-carrying elements" (Kosara; Tufte).
3. The neutral pose: claiming objectivity while hiding authorial choices.
4. Numbing spectacle: volume as aesthetic, the sublime with no return to human scale.
5. Silent omissions (Willard), versus the Du Bois plates where selection is the argument.
6. Over-cleaning: smoothing away the instrument and process. For AIA, despiking,
   normalisation and colour tables each remove evidence; know what you removed.
7. Clichéd idioms used without thought: stacked ridgelines, glowing particle flows.
8. Everything at once: Craft's tilted "hillside" "just confused the whole issue".

### The lineage taxonomy (merged into `../modes.md`)

| Mode | Core move | Exemplars | Solar-data version |
|---|---|---|---|
| Algorist / Rule-writer | The system is the work; renders are samples | Nees, Nake, Molnár, Mohr, Verostko, LeWitt, Reas | A written rule set that turns masks and activations into marks |
| Instrumentalist | The physics of the signal or device is the medium | Laposky, Franke, Whitney, Ikeda | AIA channels, detector artifacts and cadence as material |
| Witness / Indexer | Direct trace; time recorded as is | Galileo, Carrington, Maunder, Ross, Semiconductor | Raw sequences; gaps kept |
| Aggregator | Many become one, or one found in many | Salavon, Jordan, Koblin, Knowlton/Harmon | Mean/median Suns per activation cluster; cycle mosaics |
| Investigator / Critic | Data as evidence; naming; confidence coding | Du Bois, Nightingale, Haacke, Lombardi | Where the U-Net disagrees with ground truth, and why it matters |
| Cartographer / Tool-maker | Explorable interfaces; map and territory merge | Fry, Wattenberg & Viégas, Levin, Jevbratt, Legrady | Navigating the model's latent organisation |
| Humanist / Hand | Small data, hand marks, context, imperfection | Lupi & Posavec, Du Bois's studio, Annie Maunder, Cohen | Annotated renderings of single regions with their story |
| Scale-shifter | Logarithmic travel between human and cosmic scale | Eames, Denes, Ikeda | One AIA pixel → full disk → 11-year butterfly |
| Accidental Artist | Rigorous scientific graphics that become icons | Craft, Maunder | A rigorous diagnostic plot as the artwork |

**Practical takeaway:** compelling data art usually combines one mode as its spine with a
second as counterweight: Algorist + Witness (rules over honest raw data), Aggregator +
Humanist (the many, then the one), Instrumentalist + Investigator (beautiful artifacts that
also expose what the model gets wrong).
