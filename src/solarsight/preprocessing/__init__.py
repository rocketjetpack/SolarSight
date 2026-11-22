"""Preprocessing of Helioviewer AIA frames and SCSS-Net labels into a training cache.

Modules, in pipeline order:

- samples:   group annotations and their 7-channel frames into samples
- qc:        header, QUALITY-bit and image-statistics checks
- decode:    JP2 -> uint8 array at a reduced resolution level
- geometry:  disk geometry from headers; registration to a common grid
- intensity: Helioviewer byte scaling -> DN/s -> degradation-corrected asinh stretch
- labels:    polygons -> disk-normalised coordinates -> masks
- splits:    temporal month-block splits with buffers
- cache:     writes data/processed/<name>/
"""
