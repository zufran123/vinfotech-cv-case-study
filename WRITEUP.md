## Approach write-up - Case Study 1 (<=200 words)

I built a classical, CPU-only pipeline. First I align every image: I segment the blue base plate, take the minimum-area rectangle of its convex hull and perspective-warp it to a fixed frame. This removes the shift and the +-5 degree rotation, so each part has a known location. I then normalise brightness using an empty patch of plate.

Each of the 14 required components gets its own rule. Gears, circlips, nut and pinion use colour-class fractions in rings or sectors, which are rotation invariant because gears can sit at any angle. Bolts and screws use masked template matching with a position tolerance, so missing and misplaced parts are both caught. Bearing blocks and the motor plate use recall against pixels all references agree on. Thresholds and expected positions are learned from the three reference images.

Output is OK/NOT OK, named faults, and an annotated image (green present, red missing/misplaced). It runs in about 0.5 s per image.

I chose this over deep learning because there are no faulty examples to train on, and rules per part generalise to unseen faults. It breaks under large lighting or colour changes, and cannot see wrong gear orientation, tilted screws or parts hidden under gears.
