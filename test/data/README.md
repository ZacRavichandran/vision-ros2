# Recorded correspondence regression

Derived on November 5, 2026 from the user-provided 20261104-151627 bag.
The fixture contains RGB-D surfaces, color histograms and ORB keypoints/descriptors
from two successive observations of the front-facing dark car, plus another
vehicle in the same recording. It tests the depth-shift failure without loading
model weights, opening ROS sockets, or requiring the original external drive.
The feature matcher is evaluated in acquisition order (new observation, old track).
YOLO11n-seg checkpoint SHA256:
`55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152`.
