# Follow-up · Does short-term angular propagation beat holding the pose?

On the published primary V16 captures, the 5 Hz GRU had larger mean angle errors than carrying the last measured angle forward. This prompted a separate intervention after the primary test. The original scorecards and player stay unchanged.

Use the same 24-second cohort shapes, with a fresh seed 16105 and eight new 12-second physics trials. Keep all eight. Keep the original checkpoint, visual observer, camera cadence, rejection thresholds and score-before-update timing. Compare the GRU, persistence and a short-horizon hybrid on average SO(3) geodesic error across all three bodies, including a separate second-impact window. Report the same translation metrics.

The [hybrid](../unified_lab/inertial.py) retains predicted centroid motion. During the first 200 ms from the initial state or a successful refresh it uses measured angular velocity composed in the world frame. Speeds below 0.35 rad/s give zero rotation. Estimate free-flight time from height above support, vertical velocity and gravity. Cut propagation 15 ms after the estimated landing, or at 35 ms when starting within 2 mm of the floor. If perception drops out, subsequent predictions beyond 200 ms use the original GRU orientation. Project the resulting oriented shapes against the floor and walls as before.

This is a new-seed evaluation on familiar evaluation geometries. No extra sensor channels or weight updates are used.
