# Case Study 1 - Gear assembly verification

## Setup
```
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt                        # opencv-python, numpy (CPU only)
```

## Run
```
# one image  -> prints OK / NOT OK + list of faulty parts, saves outputs/<name>_annotated.png
python assembly_inspect.py --image test_images/test_01.png

# whole folder -> summary table + annotated image for every file
python assembly_inspect.py --folder test_images --out outputs --csv outputs/summary.csv
```
Options: `--refs reference_good` (reference folder), `--out outputs`, `--csv file.csv`.
~0.5 s per image on a laptop CPU.

> The script is named `assembly_inspect.py`, not `inspect.py`: a local `inspect.py` shadows Python's
> standard-library `inspect` module (imported by numpy/cv2) and crashes on start-up.

## Results on the provided test images
| image | verdict | faults |
|---|---|---|
| test_01 | NOT OK | Washer and nut on output gear missing |
| test_02 | OK | - |
| test_03 | OK | - |
| test_04 | NOT OK | Circlip on idler gear missing |
| test_05 | OK | - |
| test_06 | NOT OK | Middle (idler) gear missing (and therefore its circlip) |

## How it works
1. **Align**: segment the blue plate, convex hull -> min-area rectangle -> perspective-warp to a fixed
   1287x895 frame. Removes the shift and +-5 deg rotation (all 9 images land within ~3 px).
2. **Normalise** brightness using an always-empty patch of plate (lighting robustness).
3. **Check each of the 14 required components** (28 individual marks incl. 4 bolts, 6 screws):
   * gears / circlips / nut / pinion: colour-class fraction in a ring or sector (rotation-invariant,
     because gears may sit at any angle) + circle-fit position check;
   * bolts, screws: masked normalised template match with a position tolerance (missing *and* misplaced);
   * bearing blocks, motor plate: recall of the pixels that all references agree on;
   * connector: white block area + position + dark socket below it.
   Thresholds = 0.8 x weakest value seen in `reference_good/`; expected positions = mean over references.
4. **Report**: verdict, named faults, annotated image (green = present, red = missing/misplaced, red
   parts are labelled), summary table.

## Assumptions
1. Camera is fixed and looks straight down; plate is the only large blue object and is fully in frame.
2. Plate size in pixels is constant (same camera height); only shift and rotation <= ~5 deg vary.
3. Parts are fixed to the plate, so after alignment each part sits at its reference position;
   "misplaced" = more than 12 px (~ a few mm) from the reference position.
4. Gears may be rotated freely (spoke/hole pattern differs), so gear checks do not use orientation.
5. Part colours are consistent: brass gear tan, nut yellow, circlips dark navy, pinion near-black,
   connector white, blocks/motor plate mid-grey, plate saturated blue.
6. Lighting changes are mild and roughly global (handled by plate-brightness normalisation).
7. If the idler/compound gear is missing, its circlip is also reported missing (it cannot be there).
8. A circlip's presence confirms position of its gear; if the circlip is absent, gear position is not verified.
9. The reference images are all fault-free and cover normal variation; thresholds are derived from them.
10. Bearing blocks are checked on their visible (not gear-covered) pixels only.

## Known limitations
* Colour/threshold based: a very different lighting colour, or a part in another colour, would break it.
* Cannot detect a wrong-orientation gear (e.g. flipped), a gear of the wrong tooth count, or a loose/tilted screw.
* Hidden parts (parts under the compound gear) can only be checked via their visible portions.
* Misplacement tolerance is 12 px, so smaller offsets pass; plate size is assumed constant (no scale handling).
* Only 3 reference images, so thresholds are conservative rather than statistically tuned.
* Validated on the 6 test images plus ~11 synthetic faults (painted-out parts, shifted parts); real faults may differ.

## With more time
Learn thresholds from many more references; add a per-part learned classifier or feature matching as a
second opinion; scale-invariant alignment; confidence scores per part; unit tests and a labelled fault set.
