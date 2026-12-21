# ascii-kosmos

Space animations made of colored text. Every character cell on screen gets its own ray through a 3D scene. The color of that ray lands on a letter or a digit, then glow, tonemapping and scanlines turn the grid into a video.

Nothing here is a filtered video. Each frame is computed from scratch in Python with numpy.

## Black hole tears a star apart

A blue star swings behind a black hole, where gravity bends its light into a second image. Then the tides pull it into a long thread. The gas falls back, winds up into a glowing disk and launches two jets, and the camera drops into the shadow until the screen is black. 24 second loop. The star is made of 200,000 particles on relativistic orbits. The braking of the returning gas, the colors, the disk pattern and the jets are artistic.

![A star torn apart by a black hole, drawn in colored text](media/tidal_disruption.webp)

## Flight into Saturn's rings, seamless loop

The camera starts with the whole planet, falls towards the A ring and ends up gliding between single chunks of ice, five orders of magnitude closer. Bands turn into grooves, grooves into clumps and clumps into rocks. Then a large chunk drifts past the lens and the whole planet is back behind it, so the 24 seconds repeat without a fade.

![Flight from the whole of Saturn into its rings, drawn in colored text](media/saturn.webp)

## Supernova to neutron star

A star collapses, explodes into a glowing nebula and leaves a spinning neutron star with two jets behind. The camera finally flies into the remnant. 24 second loop, the excerpt below shows the collapse and the first jets.

![Supernova collapsing into a neutron star, drawn in colored text](media/supernova.webp)

## Galaxy merger

Two spiral galaxies pass each other, throw out long tidal tails and merge. The merger ends in a flash, two shock rings and a pair of jets. Stars and gas are 104,000 particles from a small gravity simulation. 19.7 seconds.

![Two spiral galaxies merging, drawn in colored text](media/galaxies.webp)

## Asteroid, seamless loop

An asteroid enters the atmosphere above the night side of the Earth, breaks into six pieces and explodes as an airburst. A green glowing trail drifts away with the wind while the next rock already comes in. The last frame flows into the first, so the 12 seconds repeat without a visible cut.

![Asteroid burning up in the atmosphere, drawn in colored text](media/asteroid.webp)

## Up close

At full resolution you can read the text. The words follow the story. The star is written in "red supergiant", the explosion in "supernova", which slowly turns into "neutron star". The galaxies go from "spiral galaxy" to "tidal tails" to "quasar".

![Close-up of the supernova frame showing the words neutron star](media/closeup.png)

## How it works

- `ascii_core.py` is the shared core. It builds the cell grid and the ray directions, renders the characters, adds glow, tonemapping, saturation, scanlines, vignette and grain and pipes the frames into ffmpeg. It also holds the noise functions and a blackbody color ramp.
- `supernova.py` raymarches a volume: star surface, shock ring, nebula filaments, neutron star and jets, all driven by fixed time marks.
- `galaxien.py` runs a one time simulation of two galaxy cores with dynamical friction and 104,000 test particles and caches it in `cache/` (about 1 GB). Every frame projects the particles and splats them onto the cell grid.
- `asteroid.py` mixes techniques. Earth, atmosphere, city lights and stars are analytic, the rock is a raymarched SDF, the plasma head and the hot trails are analytic glow lines and the green trail is a volume twisted by wind shear. Three passes of the same asteroid overlap in time, which makes the loop seamless.
- `saturn.py` is one camera move with an exponentially shrinking distance. Planet, rings and their shadows are analytic. The ring plane gains a new octave of noise as soon as a cell can resolve it. Close up, rays walk through three grids with at most one ice chunk per grid cell and hit exact polyhedra. The scene change happens in a frame that the large chunk covers completely.
- `sternriss.py` moves test particles on Schwarzschild orbits and caches them in `cache/` (about 1 GB). Light bending needs no ray marching through curved space: every ray stays in a plane through the hole, so one table per frame gives its path. Cells read the sky, star, disk and jets from that table, and particles use it in reverse to find their first and second image.

Frames render in parallel with `multiprocessing`, one process per CPU core minus one.

## Running it

You need Python 3.10 or newer and ffmpeg.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Still frames first, they take seconds and land in a preview folder together with a contact sheet:

```
.venv/bin/python supernova.py --preview 2 6 7.5 11 15 21
.venv/bin/python galaxien.py --sim                       # once, about 2 minutes
.venv/bin/python galaxien.py --preview 2 4.7 12 16.7 19
.venv/bin/python asteroid.py --preview 0 3 5.5 6.65 8.5 11
.venv/bin/python saturn.py --preview 0 6 9 11.6 15 19 22.7 23.1
.venv/bin/python sternriss.py --sim                      # once, about 3 minutes
.venv/bin/python sternriss.py --preview 2.7 5 8.5 13 17 21
```

Full videos at 1920 × 1080 and 30 fps:

```
.venv/bin/python supernova.py --out supernova.mp4   # about 14 minutes
.venv/bin/python galaxien.py --out galaxien.mp4     # about 4 minutes
.venv/bin/python asteroid.py --out asteroid.mp4     # about 24 minutes
.venv/bin/python saturn.py --out saturn.mp4         # about 25 minutes with --jobs 5
.venv/bin/python sternriss.py --out sternriss.mp4   # about 13 minutes with --jobs 6
```

The times are from a 6 core desktop CPU (i5-10400F). `--start` and `--end` render only a part, `--jobs` sets the number of processes.

## Fonts

The characters look best in a bold monospace font. The code picks the first one it finds out of Liberation Mono, DejaVu Sans Mono, Consolas, Menlo and Courier New and falls back to the default font of Pillow. To use another font, point `ASCII_KOSMOS_FONT` at its file:

```
ASCII_KOSMOS_FONT=/path/to/font.ttf .venv/bin/python supernova.py --preview 11
```

## Inspiration

The idea of giving every text cell its own ray and coloring a running text comes from the black hole and lotus ASCII art videos by Jon^ on TikTok. The scenes and the code in this repository are new.

## License

MIT, see [LICENSE](LICENSE).
