# Seven Passes

Still (~26 in at 300 dpi) and a build-up loop. Darkest Pass in all seven AIA channels, each
in SDO's own colours: 193 Å at the centre (the channel the coronal-hole labels were drawn
on), the ring running clockwise from the top by temperature (304, 131, 171, 211, 335, 94).
Same half-rotation window as Darkest Pass. Statement: [`statement.md`](statement.md).

## Regenerate

```
.venv/bin/python art/seven-passes/compute.py   # per-channel minimum at native 4096 px
.venv/bin/python art/seven-passes/final.py     # the still and the 2160 x 2160 build-up loop
```

`compute.py` writes `outputs/art/seven-passes/pass_4096.npz` (running minimum, the frame of
the minimum, running maximum, frame times), which `final.py` reads. `sketch.py` keeps the
"Darkest Pass, plus something" explorations that led here (date-coloured ink; seven channels
as a hexagon or a row). Iterations: [`journal.md`](journal.md).

Data: native-resolution frames from the frame store, through `SolarArchive`.
Renders: `outputs/art/seven-passes/`.
