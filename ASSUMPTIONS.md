# Assumptions - Case Study 1

The inspection system is based on the following assumptions:

1. The camera is fixed and looks straight down at the assembly.
2. The blue plate is the only large blue object and is fully visible in each image.
3. The plate has a constant pixel size; images may vary by position and rotation of approximately 5 degrees.
4. After plate alignment, components are expected to remain near their reference positions. A displacement greater than 12 pixels is treated as misplaced.
5. Gears may rotate freely, so their checks do not depend on a particular gear orientation.
6. Component colours remain reasonably consistent with the reference images.
7. Lighting changes are mild and approximately global; plate-brightness normalisation is sufficient to handle them.
8. The three reference images show fault-free assemblies and represent normal variation.
9. If the idler/compound gear is missing, its circlip is also reported missing because it cannot be present in its expected location.
10. Bearing blocks are checked only on visible pixels that are not covered by gears.
11. A circlip's presence is used to confirm the position of its gear; without the circlip, the gear position is not verified.
