#!/usr/bin/env python3

from difflib import SequenceMatcher

import cv2
import easyocr
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node

from oak_pkg.srv import OcrReadService

INSECT_KEYWORDS = {
    "BEE": ["bee", "be", "bees", "ee"],
    "BUTTERFLY": [
        "butterfly", "butter", "butterf", "butterfl",
        "butterflyy", "butterfli", "butt", "but", "fly",
        "rfly", "terfly",
    ],
    "LADYBUG": [
        "ladybug", "lady", "ladyb", "ladybu", "ladybugg",
        "ladybugs", "adybug", "ladybub", "bug", "lad",
    ],
}

OCR_SERVICE_NAME = "ocr_classify"


class OcrServiceNode(Node):
    def __init__(self):
        super().__init__("ocr_service_node")

        self.declare_parameter("use_gpu", False)
        self.declare_parameter("language", "en")

        use_gpu = self.get_parameter("use_gpu").value
        language = self.get_parameter("language").value

        self.get_logger().info("Initialising EasyOCR...")
        self._reader = easyocr.Reader([language], gpu=use_gpu)
        self._reader.readtext(np.zeros((64, 200, 3), dtype=np.uint8), detail=0)
        self.get_logger().info("EasyOCR ready and warmed up.")

        self._bridge = CvBridge()

        self.create_service(OcrReadService, OCR_SERVICE_NAME, self._handle_request)
        self.get_logger().info(f"OCR service ready on '{OCR_SERVICE_NAME}'.")

    def _handle_request(self, request: OcrReadService.Request, response: OcrReadService.Response) -> OcrReadService.Response:
        self.get_logger().info("OCR request received.")

        crop = self._decode_image(request.image_crop, response)
        if crop is None:
            return response

        raw_text = self._run_ocr(crop)
        response.raw_text = raw_text
        response.insect_class = self._classify(raw_text).upper()

        self.get_logger().info(
            f"OCR done: raw_text='{raw_text}' insect_class='{response.insect_class}'"
        )
        return response

    def _decode_image(self, image_msg, response):
        if image_msg.width == 0 or image_msg.height == 0 or len(image_msg.data) == 0:
            self.get_logger().warning("Empty or zero-size image received - returning unknown.")
            response.raw_text = ""
            response.insect_class = "unknown"
            return None

        try:
            return self._bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"cv_bridge conversion failed: {exc}")
            response.raw_text = ""
            response.insect_class = "unknown"
            return None

    def _run_ocr(self, crop: np.ndarray) -> str:
        best_text = ""
        for label, img in self._ocr_variants(crop):
            raw_text = " ".join(self._reader.readtext(img, detail=0, paragraph=False)).strip()
            insect_class = self._classify(raw_text)
            self.get_logger().info(f"OCR try {label}: raw_text='{raw_text}' class='{insect_class}'")
            if insect_class != "unknown":
                return raw_text
            if len(raw_text) > len(best_text):
                best_text = raw_text
        return best_text

    @staticmethod
    def _ocr_variants(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale = max(1, 260 // max(1, min(gray.shape[:2])))
        if scale > 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return [
            ("color", crop),
            ("gray", gray),
            ("binary", binary),
            ("binary_inv", cv2.bitwise_not(binary)),
        ]

    @staticmethod
    def _classify(raw_text: str) -> str:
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
