import json

from PIL import Image

from aura_vision import ObjectDetector, SceneDescriber
from aura_vision.object_detection import (
    position_for_bbox,
    relative_distance_for_depth,
)


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


class FakeBoxes:
    xyxy = FakeTensor([[0, 0, 30, 20], [70, 10, 95, 40]])
    conf = FakeTensor([0.9, 0.8])
    cls = FakeTensor([0, 1])


class FakeResult:
    boxes = FakeBoxes()
    names = {0: "person", 1: "chair"}


class FakeYolo:
    def predict(self, **kwargs):
        return [FakeResult()]


def test_position_uses_image_thirds():
    assert position_for_bbox((0, 0, 20, 20), 300) == "left"
    assert position_for_bbox((140, 0, 160, 20), 300) == "center"
    assert position_for_bbox((280, 0, 300, 20), 300) == "right"


def test_relative_depth_uses_near_medium_far_bins():
    assert relative_distance_for_depth(0, 0, 90) == "far"
    assert relative_distance_for_depth(45, 0, 90) == "medium"
    assert relative_distance_for_depth(90, 0, 90) == "near"
    assert relative_distance_for_depth(5, 5, 5) == "medium"


def test_distance_categories_are_json_strings():
    encoded = json.dumps(
        {
            "far": relative_distance_for_depth(0, 0, 90),
            "medium": relative_distance_for_depth(45, 0, 90),
            "near": relative_distance_for_depth(90, 0, 90),
        }
    )
    assert json.loads(encoded) == {
        "far": "far",
        "medium": "medium",
        "near": "near",
    }


def test_detection_response_is_structured_and_json_serializable():
    detector = ObjectDetector()
    detector._model = FakeYolo()

    response = detector.detect(Image.new("RGB", (100, 50)))

    assert response["type"] == "object_detections"
    assert response["detections"][0]["label"] == "person"
    assert response["detections"][0]["position"] == "left"
    assert response["detections"][0]["distance"] == "unavailable"
    assert response["detections"][1]["position"] == "right"
    assert json.loads(json.dumps(response))["image"] == {"width": 100, "height": 50}


def test_scene_description_response_is_structured():
    describer = SceneDescriber()
    describer._pipeline = lambda image, **kwargs: [
        {"generated_text": "A person sits beside a chair."}
    ]

    response = describer.describe(Image.new("RGB", (100, 50)))

    assert response["type"] == "scene_description"
    assert response["description"] == "A person sits beside a chair."
    assert response["image"] == {"width": 100, "height": 50}
