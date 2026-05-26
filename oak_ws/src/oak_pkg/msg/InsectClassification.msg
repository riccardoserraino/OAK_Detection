# Header for timestamp + frame correlation
std_msgs/Header header

# The detected bounding box this classification belongs to
# Matches the bbox from the Detection2DArray that triggered OCR
float32 bbox_x
float32 bbox_y
float32 bbox_width
float32 bbox_height

# YOLO detection confidence for the "text" box
float32 detection_confidence

# What EasyOCR physically read off the label
string raw_ocr_text

# Final classification: "bee" | "butterfly" | "ladybug" | "unknown"
string insect_class