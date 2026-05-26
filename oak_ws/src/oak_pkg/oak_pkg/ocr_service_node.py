#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge

import easyocr
import numpy as np

from oak_pkg.srv import OcrReadService


# Simple keyword matching (OCR is noisy so we include common partial matches)
INSECT_KEYWORDS = {
    "bee": [
        "bee", "be", "bees", "ee"
    ],
    "butterfly": [
        "butterfly", "butter", "butterf", "butterfl",
        "butterflyy", "butterfli",
        "butt", "but", "fly", "rfly", "terfly"
    ],
    "ladybug": [
        "ladybug", "lady", "ladyb", "ladybu",
        "ladybugg", "ladybugs",
        "adybug", "ladybub",
        "bug", "lady", "lad"
    ],
}


class OcrServiceNode(Node):

    def __init__(self):
        super().__init__("ocr_service_node")

        # OCR engine init (can be slow hence log clearly)
        self.get_logger().info("Initializing EasyOCR…")
        self._reader = easyocr.Reader(["en"], gpu=False)
        self.get_logger().info("EasyOCR ready.")

        self._bridge = CvBridge()

        # ROS2 service interface
        self._srv = self.create_service(
            OcrReadService,
            "ocr_read",
            self._handle_request,
        )

        self.get_logger().info("OCR service ready on '/ocr_read'.")

    def _handle_request(
        self,
        request: OcrReadService.Request,
        response: OcrReadService.Response,
    ) -> OcrReadService.Response:

        # Convert ROS image to OpenCV
        try:
            crop = self._bridge.imgmsg_to_cv2(
                request.image_crop,
                desired_encoding="bgr8"
            )
        except Exception as exc:
            self.get_logger().error(f"cv_bridge error: {exc}")
            response.raw_text = ""
            response.insect_class = "unknown"
            return response

        # Guard against empty crops
        if crop.size == 0:
            self.get_logger().warn("Empty crop received.")
            response.raw_text = ""
            response.insect_class = "unknown"
            return response

        # OCR + classification pipeline
        raw_text = self._run_ocr(crop)
        insect_class = self._classify_text(raw_text)

        self.get_logger().info(
            f"OCR: '{raw_text}' → {insect_class}"
        )

        response.raw_text = raw_text
        response.insect_class = insect_class
        return response

    # Run EasyOCR on image
    def _run_ocr(self, img: np.ndarray) -> str:
        results = self._reader.readtext(img, detail=0)
        return " ".join(results).strip()

    # Simple keyword-based classifier (robust to OCR noise)
    @staticmethod
    def _classify_text(raw_text: str) -> str:
        text = raw_text.lower()

        for insect_class, keywords in INSECT_KEYWORDS.items():
            if any(k in text for k in keywords):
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