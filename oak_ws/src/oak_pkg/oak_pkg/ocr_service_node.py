#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
import easyocr
import numpy as np
import cv2
import os
import time
from difflib import SequenceMatcher

from oak_pkg.srv import OcrReadService

INSECT_KEYWORDS: dict[str, list[str]] = {
    "BEE": [
        "bee", "be", "bees", "ee",
    ],
    "BUTTERFLY": [
        "butterfly", "butter", "butterf", "butterfl",
        "butterflyy", "butterfli",
        "butt", "but", "fly", "rfly", "terfly",
    ],
    "LADYBUG": [
        "ladybug", "lady", "ladyb", "ladybu",
        "ladybugg", "ladybugs",
        "adybug", "ladybub",
        "bug", "lad",
    ],
}

OCR_SERVICE_NAME = "ocr_classify"


# Service workflow:
# 1. Receive a cropped ROS Image from yolo_text_reader.
# 2. Convert it to OpenCV, save a debug crop, and try a few OCR-friendly views.
# 3. Stop at the first EasyOCR result that maps to a known insect class.
# 4. Return both raw_text and insect_class to the C++ async client.
class OcrServiceNode(Node):
    # This node exposes the OCR service used by the YOLO text reader.
    # It receives cropped images and returns the recognized raw text plus a normalized insect class.

    def __init__(self):
        super().__init__("ocr_service_node")

        self.declare_parameter("use_gpu", False)
        self.declare_parameter("language", "en")
        self.declare_parameter("debug_dir", "/tmp/ocr_crops")

        use_gpu  = self.get_parameter("use_gpu").get_parameter_value().bool_value
        language = self.get_parameter("language").get_parameter_value().string_value
        self._debug_dir = self.get_parameter("debug_dir").get_parameter_value().string_value

        self.get_logger().info("Initialising EasyOCR...")
        self._reader = easyocr.Reader([language], gpu=use_gpu)

        # Warm up the model now so the first real request is fast.
        dummy = np.zeros((64, 200, 3), dtype=np.uint8)
        self._reader.readtext(dummy, detail=0)
        self.get_logger().info("EasyOCR ready and warmed up.")

        self._bridge = CvBridge()

        os.makedirs(self._debug_dir, exist_ok=True)

        self._srv = self.create_service(
            OcrReadService,
            OCR_SERVICE_NAME,
            self._handle_request,
        )

        self.get_logger().info(f"OCR service ready on '{OCR_SERVICE_NAME}'.")

    def _handle_request(
        self,
        request:  OcrReadService.Request,
        response: OcrReadService.Response,
    ) -> OcrReadService.Response:

        self.get_logger().info("OCR request received.")

        # 1. Decode the incoming cropped ROS image.
        img_w = request.image_crop.width
        img_h = request.image_crop.height
        step  = request.image_crop.step
        enc   = request.image_crop.encoding
        dsize = len(request.image_crop.data)

        self.get_logger().info(
            f"Incoming image: w={img_w} h={img_h} step={step} "
            f"encoding={enc} data_size={dsize}"
        )

        if dsize == 0 or img_w == 0 or img_h == 0:
            self.get_logger().warn("Empty or zero-size image received - returning unknown.")
            response.raw_text     = ""
            response.insect_class = "unknown"
            return response

        try:
            # The C++ node already did the bounding-box crop.
            # Here we simply convert the incoming ROS image message into OpenCV format.
            crop = self._bridge.imgmsg_to_cv2(request.image_crop, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"cv_bridge conversion failed: {exc}")
            response.raw_text     = ""
            response.insect_class = "unknown"
            return response

        self.get_logger().info(f"Crop decoded: shape={crop.shape}")

        if crop.size == 0:
            self.get_logger().warn("Decoded crop is empty - returning unknown.")
            response.raw_text     = ""
            response.insect_class = "unknown"
            return response

        # 2. Save every crop so you can inspect OCR input in /tmp/ocr_crops.
        ts   = time.strftime("%H%M%S") + f"_{int(time.time()*1000) % 1000:03d}"
        path = os.path.join(self._debug_dir, f"crop_{ts}.jpg")
        cv2.imwrite(path, crop)
        self.get_logger().info(f"Saved debug crop: {path}")

        # 3. Run OCR and classify the text.
        raw_text, insect_class = self._read_and_classify(crop)

        self.get_logger().info(
            f"OCR done: raw_text='{raw_text}' insect_class='{insect_class}'"
        )

        response.raw_text     = raw_text
        response.insect_class = insect_class
        return response

    def _read_and_classify(self, crop: np.ndarray) -> tuple[str, str]:
        # Try a set of preprocessing variants to improve OCR accuracy on small or blurred text.
        # Return as soon as one variant yields a known insect class.
        best_text = ""
        for name, img in self._ocr_inputs(crop):
            raw_text = self._run_ocr(img)
            insect_class = self._classify(raw_text)
            self.get_logger().info(
                f"OCR try {name}: raw_text='{raw_text}' class='{insect_class}'"
            )
            if insect_class != "unknown":
                return raw_text, insect_class
            if len(raw_text) > len(best_text):
                best_text = raw_text
        return best_text, self._classify(best_text)

    @staticmethod
    def _ocr_inputs(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
        # Small text often improves after upscaling and thresholding.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale = max(1, 260 // max(1, min(gray.shape[:2])))
        if scale > 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return [
            ("color", crop),
            ("gray", gray),
            ("binary", binary),
            ("binary_inv", cv2.bitwise_not(binary)),
        ]

    def _run_ocr(self, img: np.ndarray) -> str:
        results = self._reader.readtext(img, detail=0, paragraph=False)
        return " ".join(results).strip()

    @staticmethod
    def _classify(raw_text: str) -> str:
        # OCR is noisy, so compare normalized text against keywords and class names.
        # We remove non-letter characters and then check for known insect words.
        text = "".join(ch for ch in raw_text.lower() if ch.isalpha())
        for insect_class, keywords in INSECT_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                return insect_class
            if SequenceMatcher(None, text, insect_class).ratio() > 0.72:
                return insect_class
        return "unknown"


def main(args=None):
    rclpy.init(args=args)
    node = OcrServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
