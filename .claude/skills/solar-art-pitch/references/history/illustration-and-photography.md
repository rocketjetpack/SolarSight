# Solar illustration, early photography and sun-made processes

This file covers how the Sun was drawn, engraved and painted before photography could hold its detail (1611 to 1925), how early photography and single-line imaging took over, and how artists have let sunlight make the mark directly (heliography, cyanotype, anthotype, solarisation, burning, chlorophyll, very long exposures). It ends with the few contemporary artists found who make sun prints from astronomical data. Each entry is tied back to SolarSight's material: the 2010–2026 daily AIA sweep in 7 EUV channels, annotators' outlines that disagree, U-Net predictions and activations, HMI magnetograms and the 2-minute-cadence 2024–26 images. Already covered in the existing survey and not repeated here: Galileo/Castelli sunspots, Carrington's flare sketch, the Maunder butterfly diagram, Chris McCaw's *Sunburn*, solargraphy, Charles Ross's *Solar Burn*, Lia Halloran's cyanotypes (including *Solar* at the Flatiron Institute), Melanie King, Alan Friedman, Andrew McCarthy and Druckmüller.

Researched November 2026. **[unverified]** marks claims not confirmed at a linked source. The web-search budget ran out near the end of the research, so a few secondary details (marked) could not be checked further.

**Data note (added on review):** where a lesson says "2-minute data", the project actually holds the 2024–26 synoptic material as ~44-minute stacks (171, 193, 304); a true 2-minute or 36 s window is a small re-fetch, which is new data and the user's decision. The multi-annotator outlines are MAGFiLO *filaments*. See `material.md`.

## Drawing the Sun by instrument (1611–1700)

### Christoph Scheiner, *Rosa Ursina sive Sol* (1626–30)
- **What:** Folio printed in parts at the Orsini ducal press in Bracciano. Engraved plates of daily sunspot discs, plus the instrument itself: a helioscope engraving on p. 349 and a full-page spread on p. 150 (signed by Daniel Widman) with one astronomer at a telescope and another using a helioscope. Copies at Gonville & Caius, Cambridge (M.10.8), the Linda Hall Library and Museo Galileo.
- **Why it engages:** The book shows how the picture was made, not only the spots. The helioscope projected the Sun onto white paper, and by 1625 Scheiner had put it on an equatorial mount to follow the Sun (Linda Hall). The method is drawn inside the image. [RV][PR]
- **Reception:** Galileo claimed priority; the Caius library writes that "in thinly guarded terms the "father of science" accused Scheiner, unreasonably, of the appropriation of his conclusions". Today the plates are data: Arlt et al. (2016) measured 8,167 sunspots on 798 days (1611–1631) from scans of *Rosa Ursina* and *Prodromus*, clicking the limb, the ecliptic and each spot, and matching each spot to one of thirteen cursor sizes. Some plates have an inner "observed circle" and a larger enlarged circle, and the authors measured the larger one.
- **Lesson for a SolarSight pitch:** Draw the apparatus into the plate: show the U-Net's input crop, downsampling and mask beside the Sun it outlines, the way Scheiner shows the helioscope. Arlt's re-measurement of 400-year-old plates also gives a model for treating the annotators' outlines as historical documents that can be measured again.
- **Sources:** [Caius library, Staring at the sun](http://www.cai.cam.ac.uk/discover/library/featured-books/staring-sun) · [Linda Hall, New optical technologies](https://www.lindahall.org/experience/digital-exhibitions/sun-in-early-modernity/03-optics-telescopes-and-technological-change/new-optical-technologies/) · [Arlt et al. 2016, arXiv:1608.07172](https://ar5iv.labs.arxiv.org/html/1608.07172)

### Johannes Hevelius, sunspot appendix to *Selenographia* (1647)
- **What:** Engraved solar discs from Danzig observations, each tracing a spot group's path over many days. The Science Museum holds platinotype prints of the engravings (object 1914-26/1, from p. 500): "This platinotype print shows an engraved image of the Sun's surface with sunspots on 28 October 1642", covering observations from 28 October to 6 November 1642, made by projection.
- **Why it engages:** One disc holds ten days: the spot is shown as a path rather than a position. [TV][PR]
- **Reception:** Mainly scientific. The appendix has been re-analysed as one of the few systematic records just before the Maunder Minimum **[unverified]**. The Bodleian digitised its presentation copy in 2025 **[unverified: page refused fetch]**.
- **Lesson for a SolarSight pitch:** Plot each coronal hole's centroid across the disc as a dotted track, one engraved-style plate per Carrington rotation, from the 16-year daily sweep.
- **Sources:** [Science Museum Group, Drawing of sunspots, 28 October 1642](https://collection.sciencemuseumgroup.org.uk/objects/co8024773/drawing-of-sunspots-german-28-october-1642)

### Athanasius Kircher, *Schema corporis solaris*, in *Mundus Subterraneus* (1665)
- **What:** Engraving of the Sun as a globe of fire studded with erupting volcanoes, with baroque corner vignettes (phoenix, cherub with cornucopia, sunflower, eagle). Amsterdam: Jansson & Weyerstraten, c. 1665; sheet about 15½ × 18 in. (George Glazer). The Royal Society's copy is figure 64 of the third edition (1678).
- **Why it engages:** A confident, wrong picture. Kircher had watched Etna and explored the crater of Vesuvius, and he drew the Sun by analogy with them. [SM][FA]
- **Reception:** The Royal Society describes it as "postulating that the surface is composed of many erupting volcanoes"; the dealer George Glazer as "an early view of the sun, mistakenly showing sun spots as erupting volcanoes". Hand-coloured impressions are sold in the antique print trade, and a variant was reissued in Johannes Zahn's encyclopedia **[unverified: dealer page refused fetch]**.
- **Lesson for a SolarSight pitch:** Kircher filled gaps with Earth analogies; a U-Net fills them with training priors. A Kircher-style plate of the model's false positives, the coronal holes it "sees" and no annotator drew, would be an irreverent picture of the machine's imagined Sun.
- **Sources:** [Royal Society via Google Arts & Culture](https://artsandculture.google.com/asset/schema-of-the-sun-athanasius-kircher-1602-1680/cQFXz1p6okQTRw) · [George Glazer, Three prints from Mundus Subterraneus](https://www.georgeglazer.com/archives/maps/archive-celestial/kirchertrio.html) · [Linda Hall, The subterranean earth](https://www.lindahall.org/experience/digital-exhibitions/vulcans-forge-and-fingals-cave/section-ii/02-the-subterranean-earth-1665/)

## Drawing against the camera (1860–1925)

### James Nasmyth, *Painting of Sunspot* (1860) and the "willow leaves"
- **What:** Oil, lampblack and distemper on paper, 435 × 470 mm, Science Museum (1899-61, bought from Nasmyth), painted at Penshurst. A sunspot with what Nasmyth called willow-leaf-shaped objects, painted "with photographic accuracy", with a black disc labelled "The Earth" at the same scale.
- **Why it engages:** Scale (the Earth as a small disc beside one spot) and a claim to see detail others could not. [BS][RV]
- **Reception:** The Science Museum says the features were hard to see and their existence was disputed for many years; they are now known to be granulation. De la Rue wrote to Charles Pritchard about the willow leaves in October 1863 (Epsilon). In 1865 W. R. Dawes argued that only observers already predisposed to see willow leaves reported them, and that Nasmyth's 10:1 proportion was not borne out **[unverified: digitised page refused fetch]**. By about 1880 the dispute was teaching material: a Greenwich set of "magic lantern slides designed to accompany a lecture on the Sun" includes "Solar 'Willow Leaves' (Nasmyth)" and "Solar 'Granules' (Huggins)" as consecutive slides (RMG ZBA4535.7–.8).
- **Lesson for a SolarSight pitch:** The lantern slides show a disagreement taught as two named pictures. SolarSight's annotators could be shown the same way: one slide per MAGFiLO annotator's outline of the same filament, named, projected in sequence (coronal holes have one label set, so their dispute is label against model). The Earth-to-scale disc is a cheap, strong scale device for any AIA crop.
- **Sources:** [Science Museum Group, Painting of Sunspot](https://collection.sciencemuseumgroup.org.uk/objects/co56365/painting-of-sunspot-by-james-nasmyth-1860-painting) · [RMG lantern slide ZBA4535.7](https://www.rmg.co.uk/collections/objects/rmgc-object-459545) · [Epsilon, De la Rue to Pritchard](https://epsilon.ac.uk/view/herschel/letters/Herschel6843)

### Angelo Secchi, prominence pastels (1871–72)
- **What:** Pastel drawings of prominences (one sheet 216 × 310 mm) in the historical archive of INAF–Rome Astronomical Observatory, made mainly in Hα with spectroscopic instruments on the Merz equatorial. Drafts for a paper in the Lincei proceedings; one figure is dated 11 July 1872. Secchi had kept notebook drawings of the Sun since 1858 **[unverified]**.
- **Why it engages:** Classification by hand and by weather words. Secchi sorted prominences into three classes: "distinct: those with live jets, short and large, isolated and low and mostly divergent"; "Those with a filamentous structure and less lively, enormously higher, but less shiny"; and "those with the structure with cumulus clouds". Crowded regions produced "an unspeakable confusion". [RV][PR]
- **Reception:** Archive catalogues only; no wider reception found.
- **Lesson for a SolarSight pitch:** Secchi's three classes set against SolarSight's three (coronal hole, active region, filament). A pitch could describe the model's learned clusters in Secchi's prose, or set his verbal taxonomy beside the activations.
- **Sources:** [INAF, Solar prominences observed at the Collegio Romano](https://tracieloeterra.inaf.it/index.html@p=935&lang=en.html)

### Samuel Pierpont Langley, *Typical sunspot* (December 1873)
- **What:** Drawing of the great sunspot of December 1873, made at Allegheny Observatory and reproduced as an engraving. The Lick director Edward Holden pasted a copy into his scrapbook.
- **Why it engages:** Detail at the edge of vision: the spot shown as "a dark opening in a dense set of fibers" (UCSC exhibit). [RV][SM]
- **Reception:** Walcott's 1912 National Academy memoir: "His beautiful drawing of the great sun spot of December, 1873, has not yet been surpassed in accuracy of detail, notwithstanding the great improvements since made in instruments of observation." It was reprinted in Langley's *The New Astronomy* (1888) **[unverified]**.
- **Lesson for a SolarSight pitch:** "Typical" is a claim: one drawing stood for all sunspots for decades. SolarSight could make its own "typical" coronal hole, active region and filament (a class average, or the single most confident prediction in 16 years), captioned with the same word.
- **Sources:** [UCSC Reading Nature, A typical sun spot](https://scalar.usc.edu/works/reading-nature/a-typical-sun-spot.2) · [Walcott, NAS Biographical Memoir of Langley, pp. 248–9](https://www.nasonline.org/wp-content/uploads/2024/06/langley-samuel.pdf)

### Étienne Léopold Trouvelot, *The Trouvelot Astronomical Drawings* (1881–82)
- **What:** Fifteen chromolithographs after pastels, published by Charles Scribner's Sons (plates 1881, manual 1882); NYPL Rare Book Division, digitised and public domain. Sun plates: I "Group of Sun-Spots and Veiled Spots" (17 June 1875), II "Solar Protuberances" (5 May 1873), III "Total Eclipse of the Sun" (29 July 1878, Creston, Wyoming Territory). Drawn with a fine glass reticule at the telescope's focus and paper ruled in matching squares.
- **Why it engages:** Large colour plates and an open argument for the eye over the camera. The manual's preface says photographs of most subjects are "so blurred and indistinct that no details of any great value can be secured", and that "A well-trained eye alone is capable of seizing the delicate details of structure and of configuration". [RV][WA]
- **Reception:** The pastels were shown at the 1876 Centennial Exhibition (manual). Princeton's copy is slightly warped from its many colour layers and top varnish. The NYPL scans circulated widely online from about 2012 (NBC, Space.com, Public Domain Review) **[date unverified]**. The Public Domain Review also records his "rather more unfortunate legacy": he imported gypsy moth eggs from Europe, and the species spread.
- **Lesson for a SolarSight pitch:** Chromolithography builds colour from separate stones. Print each of AIA's seven channels as its own risograph or screen layer, so the print is built the way the instrument builds the data. Trouvelot's eye-versus-camera argument maps onto annotators versus model.
- **Sources:** [Trouvelot manual, Internet Archive text](https://archive.org/stream/trouvelotastrono00trourich/trouvelotastrono00trourich_djvu.txt) · [Princeton Graphic Arts](https://graphicarts.princeton.edu/2017/08/17/trouvelots-chromolithograph-of-the-1878-eclipse) · [Public Domain Review](https://publicdomainreview.org/collections/the-trouvelot-astronomical-drawings-1882/) · [NYPL Digital Collections](https://digitalcollections.nypl.org/collections/b20798a0-c62b-012f-46d4-58d385a7bc34)

### Howard Russell Butler, eclipse triptych (1918, 1923, 1925)
- **What:** Oil paintings of three total eclipses, the first from Baker City, Oregon, with the US Naval Observatory expedition. The American Museum of Natural History triptych was commissioned by Edward D. Adams for a seven-storey astronomy hall Butler designed (never built, partly because of the 1929 crash), installed in 1930 and later mounted over the entrance to the Hayden Planetarium (1935). Other versions: Princeton (Firestone Library), Fels Planetarium (Franklin Institute), Buffalo Museum of Science.
- **Why it engages:** In the few minutes of totality the corona is visible to the eye. Photography of the time could not hold its colour or nuance, so a trained painter's notes did. [FL][SE][SM]
- **Reception:** Samuel Mitchell called the 1918 painting "true both as to form and color, a great work of art which has the added advantage of being scientifically accurate." Princeton calls the paintings "perhaps the best record of eclipses at the time". Exhibition: *Transient Effects*, Princeton University Art Museum, 22 July–15 October 2017.
- **Process:** Butler used a shorthand colour notation he had devised for auroras and sunsets. He wrote notes during totality ("just over 112 seconds" in 1918, per Wikipedia), then painted within hours from memory, the notes, and the expedition's negatives and prints. His colour theory is in *Painter and Space* (1923).
- **Lesson for a SolarSight pitch:** Butler's notation could become a live performance on the 2-minute-cadence feed: a fixed interval to take notes, then a painting from memory. The triptych format suits three states from the 16-year sweep (cycle 24 maximum, the 2019 minimum, cycle 25 maximum) rendered identically.
- **Sources:** [Princeton, triptych](https://artmuseum.princeton.edu/art/stories-perspectives/online-exhibitions-eclipse-paintings-1918-1923-and-1925-displayed-triptych) · [Princeton, Eclipse 1918](https://artmuseum.princeton.edu/art/stories-perspectives/online-exhibitions-eclipse-1918) · [Princeton, Transient Effects](https://artmuseum.princeton.edu/art/stories-perspectives/exhibition-transient-effects-solar-eclipses-and-celestial-landscapes) · [Wikipedia](https://en.wikipedia.org/wiki/Howard_Russell_Butler)

## Early solar photography and single-line imaging (1845–2003)

### Hippolyte Fizeau and Léon Foucault, daguerreotype of the Sun (2 April 1845)
- **What:** The first photograph of the full solar disc, made at the Paris Observatory. It "even showed sunspots and the solar limb" (Astronomy.com). Exposure commonly given as 1/60 s **[unverified]**; holding institution not confirmed **[unverified]**.
- **Why it engages:** A first image: the disc, its edge and its spots fixed mechanically for the first time. [RV][TV]
- **Reception:** Cited as the start of solar photography in Malherbe's history of Meudon; mostly circulated through Wikimedia reproductions.
- **Lesson for a SolarSight pitch:** Pair it with the first day of SolarSight's 2010 sweep: two "first photographs" 165 years apart, same size, same layout.
- **Sources:** [Astronomy.com](https://www.astronomy.com/today-in-the-history-of-astronomy/april-2-1845-the-first-photo-of-the-sun/) · [Malherbe 2023, arXiv:2301.11105](https://arxiv.org/abs/2301.11105)

### Warren De la Rue, eclipse photographs, Rivabellosa (18 July 1860)
- **What:** Wet-collodion plates taken with the Kew Photoheliograph (Science Museum), set up in a wooden observatory on a farmer's threshing floor in Rivabellosa, Spain. Several plates recorded prominences, which the team nicknamed "Cauliflower" and "Boomerang". In the heat they had only a few minutes to develop each plate before the collodion dried.
- **Why it engages:** Proof by agreement. Secchi photographed the same eclipse from Desierto de las Palmas, about 500 km away, and "the two sets were so similar that they proved prominences are intrinsic to the Sun" (Science Museum). [RV][SE][FA]
- **Reception:** Treated as a landmark in museum histories; the photoheliograph went on to regular solar photography at Kew.
- **Lesson for a SolarSight pitch:** Apply De la Rue's test to outlines: render only the pixels where all three annotators (and the model) agree, and show it as "what is real" beside the full disagreement. The nicknames also suggest naming coronal holes by shape.
- **Sources:** [Science Museum blog, Catching the Sun](https://blog.sciencemuseum.org.uk/catching-the-sun/)

### Jules Janssen, *Atlas de photographies solaires* (1903; often dated 1904)
- **What:** Photographs of granulation and pores taken at Meudon with a refractor built by Adam Prazmowski, on 30 × 30 cm glass plates with blue-sensitive emulsion near the G band (4300 Å). The best were printed in the atlas. A copy is digitised on Gallica, and MoMA holds an album of woodburytypes from it **[unverified]**.
- **Why it engages:** Granulation shown as a texture across the whole disc, the structure Nasmyth had argued over. [RV][PR]
- **Reception:** Malherbe: "6000 plates were exposed, but 99 % were unfortunately destroyed or lost." The atlas remained the reference for granulation until Lyot's work **[unverified]**.
- **Lesson for a SolarSight pitch:** The 99% loss is a ready concept: show the 16-year sweep with 99% of days deleted at random, then ask what can still be said about the Sun. It is also a resolution story: the camera ended the willow-leaf dispute, as a better model or more annotators might end SolarSight's.
- **Sources:** [Malherbe 2023, arXiv:2301.11105](https://arxiv.org/abs/2301.11105) · [Gallica copy](https://gallica.bnf.fr/ark:/12148/bpt6k6537575v)

### George Ellery Hale and Henri Deslandres, spectroheliograms (1892–)
- **What:** A spectroheliograph scans the solar image across an entrance slit while a second slit in the spectrum passes one line, and the plate moves in step to build a single-wavelength image. Hale at Kenwood, Chicago (1892) and Deslandres in Paris (1893) built it independently; Janssen had proposed the principle in 1869. The first Ca II K images showed bright plages, which Hale called "flocculi", from the Latin for little tufts of wool (AIP). Meudon's collection runs to more than 100,000 observations over about ten cycles.
- **Why it engages:** The Sun's atmosphere imaged without an eclipse, in the light of one element. [RV][FL]
- **Reception:** Janssen in 1906, as translated by Malherbe: "the method, that I proposed in 1869, consists in the use of a second slit to select in the spectrum, formed by the first slit, a spectral line of interest. Hale and Deslandres have skilfully applied this principle". A long argument followed over dark disc filaments; in 1928 the community accepted filaments and prominences as "two different views of the same object, either in absorption on the disk, or in emission at the limb."
- **Lesson for a SolarSight pitch:** AIA's passbands descend directly from this: each of the seven channels is one ion's light, as Ca II K was. For filaments, follow one filament to the limb and show it turning from a dark thread into a bright prominence, the 1928 settlement as a short film.
- **Sources:** [Malherbe 2023, arXiv:2301.11105](https://arxiv.org/abs/2301.11105) · [AIP, Here comes the Sun](https://www.aip.org/library/ex-libris-universum/here-comes-the-sun-historical-instruments-for-solar-observation)

### Lucien and Marguerite d'Azambuja, Meudon synoptic charts (1919–2003)
- **What:** Hand-drawn maps, one per Carrington rotation, of filaments (from Hα), bright plages (Ca II K3) and sunspots (Ca II K1v), with tables of coordinates, lengths, lifetimes and codes ("S=stable, I=unstable, f=thin, l=thick, di=discontinuous"). The series runs from rotation 876 (March/April 1919) to rotation 2008 (October 2003). For filaments, "the envelope of the varying structure is reported on the synoptic map". In 1949 Servajean and Grenat devised an anamorphic optical device to turn disc images into planispheres.
- **Why it engages:** Eighty-four years of people hand-labelling the Sun, the direct ancestor of SolarSight's annotations. [PR][TV][WA]
- **Reception:** Strict quality control: the assistant Olivieri recalled that "Mrs d'Azambuja was extremely severe concerning the quality of the work", and a visiting astronomer joked "it is as if the Sun was the property of Mrs d'Azambuja". The d'Azambujas' 1948 filament memoir was a "bible" at Meudon. Then: "The drawings were unfortunately stopped in 2003 when the last technician (Germaine Zlicaric) left Meudon." The maps are online at BASS2000.
- **Lesson for a SolarSight pitch:** The strongest single find in this file. Resume the series with the models' masks (filaments, coronal holes, active regions), drawn by pen plotter in the d'Azambuja legend, so the human series ends in 2003 and the machine series picks it up. The daily sweep starts in June 2010 (about Carrington rotation 2097), so rotations 2009–2096 are a seven-year gap: fetch new data for them (the user's decision), or leave the gap drawn as the years nobody drew. Credit the named technicians. The "envelope" rule is also a ready-made way to show a filament across a whole rotation.
- **Sources:** [Malherbe 2023, arXiv:2301.11105, §5](https://arxiv.org/abs/2301.11105)

### Annie Maunder, "the longest ray" (22 January 1898)
- **What:** Photograph of the corona at the 1898 eclipse in India, taken with a wide-field camera she had designed for Milky Way photography, on a "Sandall triple-coated plate" carried home undeveloped. She wrote: "There were 4 principal coronal streamers; their lengths were 3, 4, 4.5, and 6 diameters of the Sun, respectively."
- **Why it engages:** Faint structure reaching across the frame, many solar diameters out. [SM][RV]
- **Reception:** Dalla and Fletcher (2016) call it "the longest coronal streamer ever imaged at the time". It was published through a drawing: "It is the enlarged drawing of the 'longest coronal ray', which I photographed during the eclipse of 1898 January 22 in India." A reproduction is on display at NCAR. Her reading of the rays as spirals behind the turning Sun anticipated the Parker spiral. A good pull quote from her letters: "I am working on sunspot groups – they have the most weird idiosyncrasies".
- **Lesson for a SolarSight pitch:** Here the photograph became a drawing in order to be printed, the reverse of the usual direction. SolarSight could hand-trace model outputs back into drawings for print. Her spirals also connect coronal holes (sources of fast wind) to something the public can picture.
- **Sources:** [Dalla & Fletcher, A&G 57 (2016) 5.20](https://www.star.uclan.ac.uk/~sdalla/Dalla_Fletcher_AG2016.pdf)

## The Sun as printer

### Nicéphore Niépce, heliograph from the window at Le Gras (1827)
- **What:** Bitumen dissolved in oil of lavender on a polished pewter plate, 16.7 × 20.3 cm, exposed in a camera obscura at the window of his upstairs workroom. Harry Ransom Center, Austin (Gernsheim Collection, bought 1963). Niépce called the process "héliographie, or 'sun writing.'"
- **Why it engages:** The first surviving camera photograph, made by the Sun moving across the courtyard. [PR][TV]
- **Reception:** The Ransom Center: "After several days of exposure to sunlight, the plate yielded an impression of the courtyard." Other estimates run from about eight hours to several days.
- **Lesson for a SolarSight pitch:** "Sun writing" names this whole section. A multi-day mean of the 2-minute-cadence frames is a heliograph-length exposure of the Sun itself.
- **Process notes:** Bitumen hardens where light falls and the unhardened parts are washed away with solvent **[unverified]**. Not practical for students; photopolymer gravure plates are the usual modern studio descendant **[unverified]**.
- **Sources:** [Harry Ransom Center, The Niépce Heliograph](https://www.hrc.utexas.edu/niepce-heliograph/)

### Anna Atkins, *Photographs of British Algae: Cyanotype Impressions* (1843–53)
- **What:** Self-published in parts: cyanotype photograms of seaweed specimens with handwritten names. The Natural History Museum's volumes hold 411 plates each. "There are thought to be only 20 known copies of Anna's book, 15 of which are substantially complete."
- **Why it engages:** Specimen and image at 1:1, white on deep blue, every print made by hand. [PR][WA]
- **Reception:** NHM calls it "the first book ever to be printed and illustrated by photography" and has marked Atkins's former home with a blue Photographic Heritage plaque.
- **Lesson for a SolarSight pitch:** Treat coronal-hole masks as specimens: a cyanotype atlas, one plate per rotation, the outline contact-printed from a digital negative and labelled by hand with date and Carrington number.
- **Process notes:** John Herschel published the cyanotype in 1842. Traditional sensitiser: ferric ammonium citrate and potassium ferricyanide, brushed on paper. Atkins laid "a specimen ... directly onto dry paper and exposed to light for between 10 and 40 minutes", then washed it in water. Mike Ware: traditional cyanotype "exposures of thirty minutes or more to a typical UV light source are not unusual", while his new sensitiser "requires about two to four minutes exposure under an average UV light source". Safety (Ware): "all the chemicals are poisonous - tho' not dangerously so!"; his new sensitiser is more toxic if swallowed, and both stain. Laura Blacklow leaves prints about an hour for deep blue and works by eye rather than timer. For digital negatives, inkjet on transparency film works (Boardley, below). Very practical for a student or studio.
- **Sources:** [NHM](https://www.nhm.ac.uk/discover/anna-atkins-cyanotypes-the-first-book-of-photographs) · [Mike Ware, New Cyanotype Process](https://www.mikeware.co.uk/mikeware/New_Cyanotype_Process.html) · [BU, Laura Blacklow](https://www.bu.edu/cfa-magazine/2022/05/16/solar-art-laura-blacklow/)

### John Herschel and Mary Somerville, anthotypes (1839–45); lumen prints
- **What:** An anthotype is paper coated in crushed petal or plant juice that bleaches where sunlight reaches it. Herschel discovered it in 1839 and introduced it in his 1842 paper; Mary Somerville extended it, credited in his 1845 paper. A lumen print is a cameraless image made by laying objects on black-and-white silver gelatin paper in sunlight, with no developer.
- **Why it engages:** Colour from plants; images that never stop changing. [PR][TV]
- **Reception:** Mostly a teaching and hobby process now. Wikipedia: "The image cannot be fixed, so the paper remains sensitive to light."
- **Lesson for a SolarSight pitch:** An unfixed anthotype of an AIA disc would keep fading for the length of an exhibition: a solar portrait that declines like a cycle running towards minimum.
- **Process notes:** Anthotypes bleach, so they need a positive, not a negative. Wikipedia captions give 2 hours at noon for cherry juice and 4 hours for turmeric. Lumen prints accept old or fogged paper, need no darkroom, and give blues, purples, browns and golds; exposures run from minutes to months; fixing is optional. Both are cheap and safe.
- **Sources:** [Wikipedia, Anthotype](https://en.wikipedia.org/wiki/Anthotype) · [AlternativePhotography, Lumen printing](https://www.alternativephotography.com/lumen/)

### Lee Miller and Man Ray, solarisation (c. 1929–30), and the black Sun
- **What:** The Sabattier effect (first described by Armand Sabatier in 1862): re-exposing a negative or print part-way through development reverses some tones and leaves a dark "Mackie line" where light meets shadow. Lee Miller found it by accident in Man Ray's darkroom; Man Ray named it "solarisation". True solarisation is a different effect: extreme overexposure reverses the tone, and an overexposed Sun prints black. N. M. P. Lerebours saw this in 1842 "when he made a daguerreotype of an image of the sun"; Ansel Adams made *Black Sun, Owens Valley, California* (1939) by overexposure; Minor White's *The Black Sun* (1955) came from a shutter that froze open.
- **Why it engages:** Outlines appear by themselves at edges, and the brightest object becomes a black disc. [FL][PR][SM]
- **Reception:** Credit is still contested; the Lee Miller Archives say "it was Lee Miller who discovered the effect for herself and Man Ray". Black Sun prints by White are at MoMA and Princeton **[unverified]**.
- **Lesson for a SolarSight pitch:** Mackie lines are chemical edge detection. A solarised AIA print would draw its own outlines, which can be laid against the U-Net's and the annotators' outlines. Coronal holes are already literal black suns on the disc.
- **Process notes:** Sabattier: a brief flash of white light during development, in a black-and-white darkroom; fiddly but student-friendly. True solarisation needs exposure "1,000 to 10,000 times that required to produce the maximum density of which the material is capable" and is rare in modern emulsions. A digital imitation is a non-monotonic tone curve.
- **Sources:** [Lee Miller Archives FAQ](https://leemiller.co.uk/faqs) · [Wikipedia, Solarization (photography)](https://en.wikipedia.org/wiki/Solarization_(photography))

### Roger Ackling, sun drawings (c. 1970–2014)
- **What:** Lines burned into driftwood and found objects (clothes pegs, picture frames) by focusing sunlight through a "small hand-held magnifying glass", a method he kept "for over 40 years". He often noted the time and duration of each work. His estate is represented by Annely Juda Fine Art.
- **Why it engages:** Each burn records a quantity of sunshine; in some works the line breaks where "a cloud passed over and extinguished the beam of the sun through the glass lens". [PR][TV][WA]
- **Reception:** A long gallery career with Annely Juda; the gallery describes small, quiet works; no auction data found.
- **Lesson for a SolarSight pitch:** Ackling's gaps are the weather's record. SolarSight's missing days and instrument outages could be left as blank gaps in a burned row of 16 years of daily marks.
- **Process notes:** Hand lens, dry softwood, a sunny day, patience. Fire risk and eye strain are real: work outdoors, wear dark glasses, never look at the Sun through the lens. Very practical for a studio.
- **Sources:** [Annely Juda Fine Art, Roger Ackling](https://www.annelyjudafineart.co.uk/artists/38-roger-ackling/overview/)

### Binh Danh, chlorophyll prints (from c. 2002)
- **What:** A photographic negative is placed against a living leaf under glass in sunlight "for several weeks"; the image forms through photosynthesis and "literally becomes part of the leaf"; the best are cast in resin to fix them. His main subject (the Vietnam War) is outside this skill's scope, but the Ransom Center also acquired two of his night-sky prints.
- **Why it engages:** The image is grown by the Sun in living tissue. [PR][WA][LV]
- **Reception:** Ransom Center acquisitions (2006); Danh: "Having my work as part of the Harry Ransom Center validates its importance to the history of photography."
- **Lesson for a SolarSight pitch:** Print an AIA image into a leaf with the same Sun's light: the plant's photosynthesis runs on the visible light whose EUV counterpart AIA records. The plant becomes a second solar detector.
- **Process notes:** Negative, fresh broad leaf, glass, weeks of strong sun; results vary; resin to stop further change. Practical in a garden or on a sunny sill.
- **Sources:** [Ransom Center Magazine, Insider's perspective: Binh Danh](https://sites.utexas.edu/ransomcentermagazine/2007/01/01/insiders-perspective-artist-binh-danh/)

### Hiroshi Sugimoto, *Theaters* (from the late 1970s)
- **What:** Large-format photographs of cinema and drive-in interiors, with the shutter open for the whole film; the screen prints as a white rectangle. Sugimoto: "I'm a habitual self-interlocutor." The idea came during "a near-hallucinatory vision" while photographing at the American Museum of Natural History: "Suppose you shoot a whole movie in a single frame?" / "You get a shining screen."
- **Why it engages:** Accumulated light wipes out the content and leaves the container. [TV][SM]
- **Reception:** No critical sources were fetched beyond those below; dates for the first idea differ (1976 in Hyperallergic, 1978 in other accounts).
- **Lesson for a SolarSight pitch:** Sum every frame of the 16-year sweep: the Sun's "shining screen" would show where activity concentrates and where it never goes. The same applies to the model's masks (a 16-year probability field).
- **Sources:** [Sugimoto, Theaters](https://sugimotohiroshi.com/new-page-7) · [Hyperallergic](https://hyperallergic.com/323313/hiroshi-sugimotos-otherworldly-photographs-of-movie-theaters/)

### Michael Wesely, Potsdamer Platz and *Open Shutter* (late 1990s–2004)
- **What:** Exposures lasting "weeks, months, or even up to two" or three years with a camera he built himself: the rebuilding of Potsdamer Platz after reunification, and MoMA's renovation (shown at MoMA in 2004).
- **Why it engages:** Things that stay put dominate the image, and things that move turn transparent. [TV]
- **Reception:** MoMA exhibition, 2004; no further reception sources fetched.
- **Lesson for a SolarSight pitch:** Sugimoto's average goes to white; Wesely's keeps whatever persists. In mask terms that is mean versus persistence: long-lived polar coronal holes would survive a multi-year exposure, transient active regions would go transparent.
- **Sources:** [Wikipedia, Michael Wesely](https://en.wikipedia.org/wiki/Michael_Wesely)

## Contemporary sun prints from astronomical data

No artist was found making cyanotypes or other sun prints from SDO/AIA data specifically. The closest cases follow.

### Marian Boardley, *Solar Exposures: Cyanotypes – Eclipses & Transits* (2024)
- **What:** "I observed eclipses and planetary transits occurring between 2012 and 2024": telescope projections onto white paper, photographed on an iPhone, printed as digital negatives on Pictorico transparency film and contact-printed as cyanotypes on hand-coated paper or fabric. Shown at the Moab Arts Center ArtWalk (page dated 3 May 2024).
- **Why it engages:** The Sun prints its own eclipses. [PR][SE]
- **Reception:** Local gallery show; no wider reception found. Her page credits the process to "William Herschel"; it was his son John.
- **Lesson for a SolarSight pitch:** The workflow transfers directly: AIA image → tone curve → inkjet negative → cyanotype in sunlight.
- **Process notes:** See Atkins. Digital negatives need strong density in the shadows; test strips first.
- **Sources:** [Moab Arts, Marian Boardley and Brian Parkin](https://www.moabarts.org/artwalk-artists/marian-boardley-and-brian-parkin)

### Erika Blumenfeld, *Tracing Luminaries* (2022)
- **What:** Six prints of the marks made by Harvard's women computers on observatory glass plates (observations 1892–1923). Blumenfeld removed everything but the marks from DASCH scans, had them machine-etched into acrylic, printed them intaglio with transparent ink onto cyanotype paper (two coats, each exposed to sunlight for 20 minutes) and gilded the ink with 24-carat gold leaf.
- **Why it engages:** The annotation is the subject and the sky is removed. "They wiped the marks; I wiped the stars." [PR][WA][RV]
- **Reception:** Featured in *National Geographic* (August 2022 issue).
- **Lesson for a SolarSight pitch:** The closest precedent for an annotator-centred piece: delete the Sun, keep only the three annotators' outlines, and gild where they agree.
- **Sources:** [National Geographic](https://nationalgeographic.com/science/article/how-notes-from-the-mothers-of-astronomy-were-reclaimed-in-art)

### Ala Ebtekar, *Nightfall* (2025)
- **What:** Cyanotypes on rice paper from Hubble deep-sky negatives, laid out on a Fort Mason rooftop in San Francisco on 13 March 2025, during a partial lunar eclipse, "leaving it exposed from dusk until dawn, so that the lunar and starlight reveal the print." A book with Arion Press.
- **Why it engages:** Space-telescope data as the negative, the sky as the light source, and a dated event as the exposure. [SE][PR][TV]
- **Reception:** *The Art Newspaper*, 21 March 2025.
- **Lesson for a SolarSight pitch:** Expose an AIA negative of a given day in that day's sunlight, or expose the image of a major flare on its anniversary, so the print's date is part of the work.
- **Sources:** [The Art Newspaper](https://www.theartnewspaper.com/2025/03/21/ala-bbtekar-cyanotypes-stars-moon-lunar-eclipse-san-francisco-arion-press)

## Process cheat sheet

Figures are from the sources cited in the entries above; real exposures vary with season, hour, cloud and paper.

| Process | Light | Exposure | Fixing | Practical notes |
|---|---|---|---|---|
| Cyanotype, traditional | Sun or UV lamp | 10–40 min (Atkins, NHM); about an hour for deep blue (Blacklow); 30 min or more under a UV lamp (Ware) | Wash in water | Cheap; chemicals mildly poisonous and staining; takes inkjet digital negatives |
| Cyanotype, Ware's new sensitiser | UV lamp or sun | 2–4 min under a UV lamp | Water; Ware recommends dilute nitric acid in processing | Faster and sharper; sensitiser more toxic |
| Anthotype | Sun | 2 h (cherry), 4 h (turmeric) | Cannot be fixed | Kitchen materials; needs a positive; fades on display |
| Lumen print | Sun | Minutes to months | Optional fixer | Old or fogged silver gelatin paper; blues, purples, browns, golds |
| Chlorophyll print | Sun | Several weeks | Cast in resin | Living leaves, glass, patience |
| Sabattier (solarisation) | Darkroom light | Brief flash during development | Normal fixer | Darkroom access needed; unpredictable |
| Lens burning (Ackling) | Sun through a hand lens | Per line, weather-dependent | None | Fire and eye risk; outdoors only |
| Heliograph (Niépce) | Sun in a camera obscura | Hours to several days | Solvent wash | Historical interest only |

## Synthesis

- Before photography could hold fine structure or the corona, hand drawings made with instruments were the record, and their standing came from endorsements of accuracy (Walcott on Langley, Mitchell on Butler). SolarSight's annotator outlines belong to this tradition and can be presented as drawings, not as ground truth.
- The best material comes from disputes: willow leaves against granules, whether prominences are solar, whether filaments and prominences are one object. Each was settled by agreement between observers or by better resolution. Annotator disagreement is SolarSight's version, and the 1880 lantern slides show it can be presented as named, competing pictures.
- Scheiner, Hevelius and Hale put the apparatus in the picture. Showing the model's crop, mask and activations inside the solar image follows a 400-year convention, not a novelty.
- Hale and Deslandres's single-line images are the direct conceptual ancestor of AIA's passbands; "each channel is one ion's light" is a lineage the public can follow from 1892 to now.
- Meudon's hand-drawn synoptic charts (1919–2003) ended with the last technician; SolarSight's masks could continue them. Of everything here, this ties the project's data most directly to the history.
- Sun-made processes run on near-UV and blue light; AIA records EUV. A cyanotype or chlorophyll print of an AIA image is the Sun printing a portrait in light it cannot be seen in, and exposure time (Atkins's minutes, Niépce's days, Danh's weeks, Ackling's cloud gaps) becomes part of the piece.
- Accumulation (Hevelius's tracks, Sugimoto's shining screen, Wesely's persistence) is the natural form for a 16-year daily sweep, and the choice between mean and persistence is itself a design decision worth showing.
- Loss and fading (Janssen's 99% of plates gone, unfixable anthotypes) give an elegiac register for an archive project without needing a political frame.

## Untried moves

1. **Resume the Meudon synoptic charts** with the models' masks, pen-plotted in the d'Azambuja legend; the human-to-machine handover is the story, and the 2003–2010 gap (before the daily sweep begins) is either new data or a visible silence.
2. **A cyanotype specimen book of coronal holes** after Atkins: one contact-printed mask per rotation, handwritten date and Carrington number; physical, cheap, crit-friendly.
3. **Annotator lantern slides** after the Nasmyth/Huggins pair: each annotator's outline of the same feature as a named slide, projected in sequence in a talk.
4. **Seven-layer chromolithograph-style print**: each AIA channel as its own risograph or screen layer, so the print's construction mirrors the instrument's.
5. **Solarised AIA prints** in a darkroom, where the Mackie lines draw their own outlines, displayed against model and annotator outlines (chemical versus neural edge detection).
6. **A fading anthotype Sun**: turmeric or beet emulsion exposed under an AIA positive and left unfixed, so it fades over the exhibition run.
7. **Chlorophyll print of the Sun** on a leaf, after Binh Danh: an EUV image printed by the visible light that drives photosynthesis.
8. **Ackling-style burned record**: one burn mark per day of the 2010–2026 sweep, with SolarSight's data gaps and the day's real cloud gaps both left visible.
9. **Butler-style timed notation** on the 2-minute-cadence feed: notes taken in a fixed window, then a painting from memory, shown beside the data frame.
10. **Exposure-by-event cyanotypes** after Ebtekar: each AIA negative exposed in sunlight on the anniversary of its own date, or during the next eclipse.
