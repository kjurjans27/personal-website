# Painted extensions

How a painting carries on past its canvas. Nothing here runs when the website is published; it is only for making a new one.

1. `synth.py` marks the passages of the painting that paint may be taken from.
2. `quilt.py` fills the new area with whole passages of real paint, joined along the least visible path (like a clone tool).
3. `paint.py` works out the brush strokes and when the paint reaches every point, and writes `fountain.json`, which goes in `content/extensions`.

Needs: numpy, opencv-python, scipy, PyMaxflow.
