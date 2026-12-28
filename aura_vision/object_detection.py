import time
from typing import Any

from PIL import Image

from aura_vision._image import ImageSource, load_rgb_image


def position_for_bbox(
    bbox: tuple[float, float, float, float],
    image_width: int,
) -> str:
    """Classify a box by its center using equal-width image thirds."""
    center_x = (bbox[0] + bbox[2]) / 2
    if center_x < image_width / 3:
        return "left"
    if center_x < 2 * image_width / 3:
        return "center"
    return "right"


def relative_distance_for_depth(
    object_depth: float,
    low_depth: float,
    high_depth: float,
) -> str:
    """Map relative inverse-depth values into frame-relative distance labels."""
    if high_depth <= low_depth:
        return "medium"
    fraction = (object_depth - low_depth) / (high_depth - low_depth)
    if fraction < 1 / 3:
        return "far"
    if fraction >= 2 / 3:
        return "near"
    return "medium"


class ObjectDetector:
    """Detect objects and estimate their image-relative positions."""

    def __init__(
        self,
        model_id: str = "yolo11n.pt",
        device: str | None = None,
        depth_model_id: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.depth_model_id = depth_model_id
        self._model: Any = None
        self._depth_pipeline: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_id)
        return self._model

    def _get_depth_pipeline(self) -> Any:
        if self.depth_model_id is None:
            return None
        if self._depth_pipeline is None:
            from transformers import pipeline

            kwargs: dict[str, Any] = {}
            if self.device is not None:
                kwargs["device"] = self.device
            self._depth_pipeline = pipeline(
                "depth-estimation",
                model=self.depth_model_id,
                **kwargs,
            )
        return self._depth_pipeline

    @staticmethod
    def _estimate_depths(
        pipeline_model: Any,
        image: Image.Image,
        boxes: list[tuple[float, float, float, float]],
    ) -> list[str]:
        import numpy as np

        depth_image = pipeline_model(image)["depth"]
        depth_map = np.asarray(depth_image, dtype=float)
        if depth_map.ndim == 3:
            depth_map = depth_map[..., 0]
        if depth_map.ndim != 2 or not depth_map.size:
            raise RuntimeError("Depth model returned an invalid depth map")

        low_depth, high_depth = np.percentile(depth_map, [33, 67])
        image_width, image_height = image.size
        map_height, map_width = depth_map.shape
        distances = []
        for x1, y1, x2, y2 in boxes:
            left = max(0, min(map_width - 1, int(x1 * map_width / image_width)))
            right = max(left + 1, min(map_width, int(x2 * map_width / image_width)))
            top = max(0, min(map_height - 1, int(y1 * map_height / image_height)))
            bottom = max(top + 1, min(map_height, int(y2 * map_height / image_height)))
            object_depth = float(np.median(depth_map[top:bottom, left:right]))
            distances.append(
                relative_distance_for_depth(
                    object_depth,
                    float(low_depth),
                    float(high_depth),
                )
            )
        return distances

    def detect(self, source: ImageSource) -> dict[str, Any]:
        """Return detected objects in a stable, JSON-serializable schema."""
        image = load_rgb_image(source)
        predict_kwargs: dict[str, Any] = {"source": image, "verbose": False}
        if self.device is not None:
            predict_kwargs["device"] = self.device

        model = self._get_model()
        depth_pipeline = self._get_depth_pipeline()
        started = time.perf_counter()
        results = model.predict(**predict_kwargs)
        if not results:
            raise RuntimeError(f"Model {self.model_id!r} returned no results")

        result = results[0]
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()
        names = result.names

        coordinates = [
            (float(x1), float(y1), float(x2), float(y2))
            for x1, y1, x2, y2 in xyxy
        ]
        distances = (
            self._estimate_depths(depth_pipeline, image, coordinates)
            if depth_pipeline is not None and coordinates
            else ["unavailable"] * len(coordinates)
        )
        inference_ms = (time.perf_counter() - started) * 1000

        detections = []
        for bbox, confidence, class_id, distance in zip(
            coordinates,
            confidences,
            class_ids,
            distances,
        ):
            x1, y1, x2, y2 = bbox
            detections.append(
                {
                    "label": names[int(class_id)],
                    "class_id": int(class_id),
                    "confidence": round(float(confidence), 4),
                    "position": position_for_bbox(bbox, image.width),
                    "bbox": {
                        "x_min": round(x1, 2),
                        "y_min": round(y1, 2),
                        "x_max": round(x2, 2),
                        "y_max": round(y2, 2),
                    },
                    "bbox_normalized": {
                        "x_min": round(x1 / image.width, 4),
                        "y_min": round(y1 / image.height, 4),
                        "x_max": round(x2 / image.width, 4),
                        "y_max": round(y2 / image.height, 4),
                    },
                    "distance": distance,
                }
            )
        return {
            "type": "object_detections",
            "model": self.model_id,
            "distance_method": (
                "relative_monocular_depth"
                if self.depth_model_id is not None
                else "unavailable"
            ),
            "image": {"width": image.width, "height": image.height},
            "detections": detections,
            "inference_ms": round(inference_ms, 2),
        }
