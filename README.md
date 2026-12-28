# AURA AI Visual Intelligence

Python modules for image-based scene description and object detection. Both
modules load pretrained weights lazily, so importing `aura_vision` does not
download models or initialize a GPU.

## Setup

Use Python 3.10 or newer. Install PyTorch using the command appropriate for the
host's CPU/GPU from [the PyTorch install selector](https://pytorch.org/get-started/locally/),
then install this project:

```powershell
python -m pip install -e ".[test]"
```

For optional relative depth estimates, install the extra:

```powershell
python -m pip install -e ".[depth]"
```

The first inference downloads model weights from Hugging Face (BLIP and the
optional depth model) and Ultralytics (YOLO). Choose `device="cpu"` or a
supported Ultralytics device such as `"0"` to select inference hardware.

## Integration (Teammate 3)

Pass an image path, `pathlib.Path`, or a Pillow image. Each method returns a
JSON-serializable dictionary; use `json.dumps(result)` to send it over an API
or voice pipeline.

```python
import json

from aura_vision import ObjectDetector, SceneDescriber

image_path = "sample.jpg"
caption = SceneDescriber().describe(image_path)
detections = ObjectDetector().detect(image_path)

print(json.dumps(caption))
print(json.dumps(detections))
```

The scene response includes `type`, `model`, `image`, `description`, and
`inference_ms`. The detection response includes `type`, `model`,
`distance_method`, `image`, `detections`, and `inference_ms`. Each detection
has a label, class ID, confidence, left/center/right position, pixel and
normalized bounding boxes, and a distance category.

Distance defaults to `"unavailable"` because a single RGB image does not
provide metric distance. To request frame-relative near/medium/far estimates,
configure a compatible Hugging Face depth-estimation model, for example:

```python
detector = ObjectDetector(
    depth_model_id="depth-anything/Depth-Anything-V2-Small-hf"
)
result = detector.detect(image_path)
```

These are relative monocular depth categories, not physical measurements;
they can be wrong for unusual scenes. The optional depth model needs NumPy,
installed by the `depth` extra. Model loading and inference errors are raised
to the caller.

## Tests

```powershell
python -m pytest
```

The unit tests cover deterministic spatial and relative-depth categorization.
For a real inference smoke test, run the integration example against a
representative image; initial runs include model download and warm-up time.
