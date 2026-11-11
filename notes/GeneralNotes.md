# General Notes on SolarSight Creation

## Overview
Two goals:
1. Scientific & Technical goal is to build a ML system to identify and perform segmentation of solar structures starting with coronal holes from the Solar Dynamics Observatory. 
2. Artistic goal is to turn the detections into compelling visualizations like solar portraits, feature maps, visualizations of uncertainty in the model, or an atlas of observed features.

# Work Log
## 2026-11-11:
1. Created project directory skeleton and initialized the uv environment for Python 3.12.13. 
2. Cloned the SCSS-Net github repo from https://github.com/space-lab-sk/scss-net
3. Began inspection of SCSS-Net data

### SCSS-Net Data Exploration
SCSS-Net is a published set of annotations for solar active regions and coronal holes that was presented in https://arxiv.org/pdf/2109.10834  
Within the repo there are a few python scripts, a couple of notebooks, and zip files containing the annotation data for active regions (ar_custom.zip) and coronal holes (ch_custom.zip).  
The repo does not contain the raw SDO imagery or downsampled imagery.  
The format of the annotation files is:

```
DATE: {Year}-{Month}-{Day} {Hour}:{Minute}{Second}.{microsecond}
RADIUS: {Apparent solar disk radius in pixels?}

CH: {Identified Coronal Hole Number}
  {A list of polygon vertices for a shape}
```

Each annotation file can contain multiple CH records defining more than one coronal hole for that observation.

The original processing workflow for SCSS-Net is:
1. Custom annotation text parsing
2. Obtain a 193-A SDO AIA image at 1024x1024 pixels from Helioviewer
3. Rasterize polygons at 4096x4096 resolution then scale to 1024x1024
4. Validate alignment visually
5. Apply a mask isolating the solar disk

### Validate one image with annotation