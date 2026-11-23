# Darkest Pass

Still. The darkest value each point of the disk reached in 193 Å over thirteen daily images
(21 August to 3 September 2015, half a solar rotation), with no derotation: coronal holes
smear into dark lanes as the Sun carries them across. Statement and colophon:
[`statement.md`](statement.md).

## Regenerate

```
.venv/bin/python art/darkest-pass/sketch.py final
```

`sketch.py <step>` holds every iteration logged in [`journal.md`](journal.md): `rotations`,
`windows <CR>`, `tied`, `tone`, `upper`, `print`, and `final` (the finished piece: 16-bit TIFF
and PNG with the statement embedded). `immerse.py` and `immerse2.py` are the looking stage
(contact sheets and 1:1 crops, no art decisions).

Data: the SCSS-Net cache (`data/processed/scss_net_v2`) via `SolarArchive`.
Renders: `outputs/art/darkest-pass/` (the finished run is `20261121-181040-final`).

This was the data-art skill's stills pilot (formerly `art/_studies/letter-study`); its
friction log is in `.claude/skills/data-art/evals/stills-pilot-friction.md`.
