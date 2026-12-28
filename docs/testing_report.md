# Visual AI Testing and Performance Report

## Status

No project image dataset or pre-existing model benchmark is present. Therefore,
no accuracy score or hardware performance figure is claimed in this report.
The package includes deterministic unit tests for left/center/right assignment
and relative-depth binning; run them with `python -m pytest`.

## Accuracy evaluation plan

Evaluate the selected YOLO model on a labeled, representative set with
daylight, low-light, blur, occlusion, and crowded-scene examples. Report
precision, recall, and mAP at IoU 0.50 and 0.50:0.95, overall and by condition.
For scene captions, use human review for factual correctness, coverage of
salient elements, and suitability for short voice output; object-detection
metrics do not measure caption quality. Keep a fixed held-out split and record
the dataset, annotation policy, model IDs, and confidence threshold.

## Performance evaluation plan

On each target device, record device/OS, Python and library versions, model
IDs, input dimensions, and whether the model is cold or warmed. Measure model
load time separately from inference, then report median and p95 inference
latency over at least 100 warmed images. Measure captioning, detection, and
optional depth estimation separately and together. Include low-light,
blurred, and crowded images in the timing set, and document any resizing or
confidence-threshold settings.

## Known limitations

- BLIP captions and YOLO detections can omit or misidentify scene elements;
  performance must be measured on AURA's intended camera/domain data.
- Left/center/right is based on the detected box center and equal image-width
  thirds; it is not a camera-relative or world-coordinate estimate.
- Depth output is relative to the image and model, not metric distance.
- Initial use downloads pretrained weights and can be substantially slower
  than warmed inference.
