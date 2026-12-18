# V9 and V10 · Independent evaluation protocol

This protocol fixes the comparison before the test capture. It follows the idea of grading physical use alongside geometry in [Prana Labs' 3DSceneBench](https://github.com/PranaLabs/3DSceneBench). Scenes, observations, scores, solvers, tasks and executors are local. The results have no official benchmark standing.

## Units and split

- Isaac Sim 6.2.0-rc.14, RTX for posed images and PhysX CPU at 120 Hz for three seconds per test.
- Four development scenes, seeds 260901–260904. Twelve evaluation scenes, seeds 261203–261214. No test-seed retries. The bootstrap sampling unit is a scene, since object instances within it share cameras.
- Each scene has six non-overlapping work objects, randomly assigned to six jittered positions with unrestricted yaw. A drawer, a hinged cabinet, a bin and a guided T-shaped tool recur with new dimensions. Two extra shapes per scene come from disjoint development and test families. Development uses a stair and a post. Evaluation uses arches, spools, forks, crosses, open wells and elbows. The generator knows these categories. The geometry fitter has no templates or label input.
- Seven calibrated 512 × 320 fitting images, followed by two withheld poses. All cameras see the same static scene. The first fit is oblique. There is one overhead fit. The unit of stored optical-axis depth is 0.1 mm and 65535 denotes distant background. CV camera coordinates point right, down and forward. Pixel centres have a 0.5 offset. The world floor, camera intrinsics and extrinsics are known. The packaged RGB channels permit visual inspection. The baseline uses depth only.
- These are synthetic upright work objects on a common support. Layouts, orientations, dimensions and some topology vary. The design excludes piles, full rooms, uncalibrated video, sensor noise, real camera data and open-vocabulary recognition.

## V9 · Geometry

Reconstruct one 270 × 180 × 70 binary grid at 8 mm pitch. The minimum world corner is (−1.08, −0.72, 0) metres. The reference is the union of actual box and cylinder solids evaluated at voxel centres, including internal geometry. A visible surface excludes cells in front of it with 2 mm axial tolerance. Require positive support from at least one image. Compare one oblique view with all seven. Fit both volumes before reading either held view or the physical description.

The primary measure is full-grid intersection over union (IoU), averaged equally over scenes. Report paired seven-minus-one gains with a percentile interval from 10,000 scene resamples using seed 5902. Report secondary measures separately.

1. Boundary F1 uses unweighted six-neighbour surface cells and a 16 mm nearest-neighbour tolerance in each direction.
2. Extra-shape IoU uses the union of the two extra objects' nearest-centre regions in XY. False positives in those regions count. This diagnostic uses reference positions during scoring.
3. Withheld silhouette IoU compares rays through occupied cells and measured object masks above 10 mm. Average the two camera scores within each scene. Texture similarity has no role.
4. Instances are 26-connected components with at least 80 voxels and a nondegenerate planar hull. Fit a minimum-area XY rectangle, then match by minimum total XY centre distance with a 120 mm acceptance limit. No object count is provided to the fitter. Report matched instances and total candidates.
5. For physical fixture generation only, subtract a fixed 12 mm from fitted planar extents and 2 mm from height. This outer-cell correction comes from oversize estimates on the four development scenes. Preserve the raw sizes and score all occupancy metrics before this adjustment.

## V10 · Direct mesh test

Compile each of the three full-scene volumes (reference solids, one view, seven views) into an unsmoothed static triangle collider. A 28 mm radius ball is released 225 mm above the actual container rim at the prescribed reference XY. Success requires a measured descent greater than 100 mm, containment, a centre height of 41 ± 6 mm throughout seconds one to three and less than 4 mm drift over the final half second. The support plane alone would yield 28 mm and fail. The same test runs on all volumes. Report all three rates and any reference failures. This test uses the reconstructed geometry directly, including its gaps and occlusion errors.

## V10 · Four mechanism and contact probes

Static images cannot identify the hidden linkage of a closed cabinet. The second track explicitly supplies the task type and uses centre matching to associate a recovered extent with a known mechanism. Each fixture runs in isolation at canonical orientation. Three parallel arms use the same executor logic on the reference dimensions, recovered dimensions and recovered dimensions with one invisible fault. These fixtures test physical behavior given that mechanism prior. Their scores do not measure automatic joint discovery.

| Probe | Three consecutive stages | Paired fault |
|---|---|---|
| Drawer | Start stable and open at least 90% of 0.72 depth, hold at least 88%, close to 4 mm | Stop at 0.22 depth |
| Door | Start stable and open at least 90% of 82°, hold at least 88%, close to 2° | Hinge stops at 24° |
| Container | Drop more than 100 mm without penetrating the floor beyond tolerance, enter by 0.8 s, settle inside at 41 ± 4 mm | Invisible solid insert |
| Tool | From rest move a free block at least 40 mm by 1 s, arrive within 20 mm of target by 1.9 s, remain there after withdrawal | Missing blade collider |

The joint tests check guide alignment and rotation, measure opening by 1.35 s, hold from 1.40 to 1.85 s and closing from 2.90 s. Both loose-payload tests require less than 4 mm terminal drift. Score actual body XYZ and XYZW quaternion samples only. A failed stage blocks credit for later stages. Missing or unbuildable reconstructions fail. Count a discriminated pair only if the reference and reconstructed unit pass, the faulty unit exists and it fails. A high rate describes these seeded faults alone.

The initial development ball could transiently penetrate the support. The frozen test uses a 27 mm contact offset on the ball to anticipate one tick of travel and a zero rest offset. The probe checks the minimum height as well as the resting position. Both static voxel contacts and moving fixture traces are public for inspection.
