# SolarSight live: every hour, the model outlines coronal holes in the newest SDO/AIA images
# and tracks them in a SQLite catalogue; a web page scrubs through the catalogue over
# Helioviewer's images. No image is kept. See deploy/README.md.
#
#   docker build -t solarsight-live deploy/
#   docker build -t solarsight-live --build-arg SOLARSIGHT_REF=<branch|tag|commit> deploy/
FROM python:3.12-slim

ARG SOLARSIGHT_REPO=rocketjetpack/SolarSight
ARG SOLARSIGHT_REF=main

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# CPU PyTorch: an hourly frame takes seconds on a CPU, and the CUDA wheels add gigabytes.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6" "torchvision>=0.21"

# The commit the ref points at: when it moves, this layer and the install below rebuild.
ADD https://api.github.com/repos/${SOLARSIGHT_REPO}/commits/${SOLARSIGHT_REF} /opt/solarsight-ref.json

# The repository's tarball: no git needed, and the scss-net submodule is not fetched.
RUN pip install "solarsight[web] @ https://github.com/${SOLARSIGHT_REPO}/archive/${SOLARSIGHT_REF}.tar.gz" \
 && python -c "import json; print('solarsight', json.load(open('/opt/solarsight-ref.json'))['sha'])"

RUN useradd --create-home --uid 1000 solarsight \
 && mkdir -p /data /seed \
 && chown solarsight:solarsight /data
USER solarsight
WORKDIR /home/solarsight

# The model (downloaded once from the GitHub release, SHA-256 checked) and the catalogue live in
# /data. A seed catalogue mounted at /seed/solarsight-seed.sqlite is copied in on first start.
ENV SOLARSIGHT_HOME=/data \
    SOLARSIGHT_DB=/data/solarsight.sqlite \
    SOLARSIGHT_SEED=/seed/solarsight-seed.sqlite \
    SOLARSIGHT_DEVICE=cpu
VOLUME /data
EXPOSE 8000

HEALTHCHECK --interval=5m --timeout=10s --start-period=5m \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/status', timeout=5)"

CMD ["solarsight-service", "serve"]
