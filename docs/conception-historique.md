# Design notes

The bicycle model uses the rear axle as its reference point and advances at 10 Hz. The parking bay has two neighboring vehicles. An analytic expert builds a reversible approach by simulating a forward exit from the parked pose and following that path backwards. A successful episode requires the fully stopped vehicle to fit inside the bay, satisfy the heading tolerance, and avoid collision.

The policy observes seven vehicle and target features, plus synchronized front and rear images in the visual pipeline. Its targets are normalized steering and signed speed, where negative speed is reverse. The π0.5 policy uses a ten-step action horizon and trains the two labeled action channels. SAC receives the vehicle features and the current nominal action. Its corrections are bounded before they are added to the nominal action.

Seeded train, validation and test starts define reproducible comparisons within this scenario family. Use paired closed-loop evaluation and retain failed trajectories when reporting results.
