"""Tools for making data-driven art from SolarSight's data and models.

The skill that explains how to use them is ``.claude/skills/data-art/SKILL.md``.

Modules (import the one you need; nothing is imported eagerly):

- ``sources``  frames (float, in a stated unit), label polygons and masks, model
               probability maps and activations, by sample id
- ``tone``     tone curves to [0, 1] that report their parameters (asinh, log, MGN, ...)
- ``color``    OKLab/OKLCH ramps, lightness checks, duotones, chromatic-order composites
- ``export``   physical sizes, dithered quantisation, PNG and 16-bit TIFF with ICC + metadata
- ``studio``   reproducible runs: params, seed, git state, sketch copy, honesty ledger, colophon
- ``review``   contact sheets and multi-scale review crops sized for the agent to read

Code moves here from a piece's sketch only when a second piece needs it or when it encodes
data correctness (the skill's promotion rule).
"""
