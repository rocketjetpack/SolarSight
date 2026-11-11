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

### Validate one image with annotations

The `notebooks/explore_scss_net.ipynb` notebook validates that:
1. Annotation information can be extracted from the SCSS-Net ZIP archive files on the fly.
2. All required information for an annotation to be matched to a solar observation image are present.
3. Helioviewer API can provide the image upon request for the observation.
4. The polygon vertices from the SCSS Net annotation can be overlaid on the solar image cleanly without error or obvious visual problems.
5. The annotation can be converted into the Pydantic model contract that is constructed for annotation validation and saving/loading.

The final step for the day is to create a one-off script to bulk convert all the active region and coronal hole annotations from SCSS Net into SolarSight data structures that will later be used for training.

Claude was used to write pytest tests for the SCSS Net ingest workflow.

### Ingest of SCSS Net data

A workflow to convert the text records from the SCSS net archives into JSON files was built and tested successfully. The Pydantic contract has paid for itself already! There are:
- 5 records in the Active Region (ar_custom.zip) data set that have invalid polygons (2 or fewer vertices)
- 12 records in the Coronal Hole (ch_custom.zip) data set that have issues. 4 records have invalid polygons, and 8 records have zero polygons.

Invalid polygons are easy to discard, and I chose to discard the entire observation rather than discarding only the invalid polygon. Training on an image that has a very clear feature that was not labelled in the training data is pretty bad sounding, thus discarding the entire observation from the dataset.

The records with zero polygons are even more murky. I cannot tell if they are positive affirmations that no coronal hole is present in the observation, or if coronal holes were present but failed to be labelled. I once again chose to simply discard these records from ingest.

That leaves a cumulative 1053 records that successfully converted from the SCSS Net format to my own format without any validation issues.