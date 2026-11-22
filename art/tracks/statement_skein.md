# Skein

*Still image, 4096 × 4096 px. 2026.*

A neural network trained to find coronal holes and active regions was run on all 868 days
of SDO observations in the archive, 2012 to 2015. Every region it found was followed from
day to day as the Sun carried it across the disk, and each path is drawn as a thread along
its latitude. Active regions are the bright threads, coloured by when they were seen, from
ochre in 2012 to blue in 2015. Coronal holes are grey. Over the four years the two belts of
activity close in on the equator: the skein's outer edges are 2012 and its inner edges
2015. This is the solar cycle's slow migration, traced here from the model's own detections.

**Mode:** documentary positions, interpretive line. Centroids are area-weighted on the
sphere and tracked with the Sun's differential rotation; between observations each thread
follows its latitude circle. The tracks are the model's predictions, not the annotators'
labels. Data: NASA/SDO AIA via Helioviewer; model trained on SCSS-Net labels.
