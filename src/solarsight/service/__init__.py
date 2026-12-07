"""SolarSight live: a container that runs the model on the latest AIA images every hour,
tracks the coronal holes in a SQLite catalogue (``tracking.database``), and serves a page that
scrubs through the catalogue over Helioviewer's images. ``python -m solarsight.service`` (or
``solarsight-service``) runs it; ``deploy/`` has the container."""
