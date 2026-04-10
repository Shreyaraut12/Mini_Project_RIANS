"""
detector.py — DualModelDetector: custom YOLOv8s (best.pt) + COCO YOLOv8n.
Both models use ByteTrack via Ultralytics built-in tracker.
GMC warnings suppressed globally via logging level.
"""

import logging
from ultralytics import YOLO

# Suppress "not enough matching points" GMC spam from ByteTrack
logging.getLogger("ultralytics").setLevel(logging.ERROR)

# Absolute path to the fine-tuned custom model
CUSTOM_MODEL_PATH = (
    r"C:\Users\ASUS\Desktop\Mini Project"
    r"\Assistive_navigation\runs\detect\train3\weights\best.pt"
)


class DualModelDetector:
    """
    Runs two YOLO models per frame:
      - custom model (best.pt / YOLOv8s): VI-specific hazards at conf=0.4
      - COCO model   (yolov8n.pt):        relevant road/person classes at conf=0.5

    Track IDs are kept separate:
      - Custom: raw IDs (id_offset=0 applied by caller)
      - COCO:   id_offset=10000 applied by caller to prevent ID collision
    """

    # COCO class IDs relevant to VI navigation
    COCO_CLASS_IDS = [
        0,   # person
        1,   # bicycle
        2,   # car
        3,   # motorcycle
        5,   # bus
        7,   # truck
        9,   # traffic light
        11,  # stop sign
        16,  # dog
        56,  # chair
    ]

    def __init__(self):
        self.custom_model = YOLO(CUSTOM_MODEL_PATH)
        self.coco_model = YOLO("yolov8n.pt")   # nano — fast, CPU-friendly

        # Debug: print both model name dicts at startup so we can verify
        # which model is responsible for each class (e.g. person).
        print("=== Custom model classes ===")
        print(self.custom_model.names)
        print("=== COCO model classes (filtered) ===")
        coco_filtered = {k: v for k, v in self.coco_model.names.items()
                         if k in self.COCO_CLASS_IDS}
        print(coco_filtered)
        print("Dual model detector ready (ByteTrack)")

    def detect(self, frame):
        """
        Run both models with ByteTrack on a single frame.

        Args:
            frame: BGR numpy array from OpenCV.

        Returns:
            (custom_boxes, coco_boxes, custom_names, coco_names)
            Boxes may be None or have .id == None if no detections.
        """
        custom_results = self.custom_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.4,
            iou=0.5,
            verbose=False,
        )

        coco_results = self.coco_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.5,
            iou=0.5,
            verbose=False,
            classes=self.COCO_CLASS_IDS,
        )

        custom_boxes = custom_results[0].boxes
        coco_boxes   = coco_results[0].boxes

        return (custom_boxes, coco_boxes,
                self.custom_model.names,
                self.coco_model.names)


# Backward-compatible alias — main.py imports ObjectDetector
ObjectDetector = DualModelDetector
