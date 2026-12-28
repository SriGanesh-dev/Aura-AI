import time
from typing import Any

from aura_vision._image import ImageSource, load_rgb_image


class SceneDescriber:
    """Generate a concise natural-language description of an image."""

    def __init__(
        self,
        model_id: str = "Salesforce/blip-image-captioning-base",
        device: int | str | None = None,
        max_new_tokens: int = 48,
    ) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._pipeline: Any = None

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            from transformers import pipeline

            kwargs: dict[str, Any] = {}
            if self.device is not None:
                kwargs["device"] = self.device
            self._pipeline = pipeline(
                "image-to-text",
                model=self.model_id,
                **kwargs,
            )
        return self._pipeline

    def describe(self, source: ImageSource) -> dict[str, Any]:
        """Return a short caption and timing in a JSON-serializable mapping."""
        image = load_rgb_image(source)
        captioner = self._get_pipeline()
        started = time.perf_counter()
        result = captioner(
            image,
            max_new_tokens=self.max_new_tokens,
        )
        inference_ms = (time.perf_counter() - started) * 1000
        description = result[0]["generated_text"].strip()
        if not description:
            raise RuntimeError(f"Model {self.model_id!r} returned an empty caption")
        return {
            "type": "scene_description",
            "model": self.model_id,
            "image": {"width": image.width, "height": image.height},
            "description": description,
            "inference_ms": round(inference_ms, 2),
        }
