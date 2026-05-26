#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "cv_bridge/cv_bridge.h"
#include "oak_pkg/srv/ocr_read_service.hpp"
#include "oak_pkg/msg/insect_classification.hpp" 
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"
#include <cstdlib>
#include <csignal>
#include <string>
#include <future>

using OcrReadService        = oak_pkg::srv::OcrReadService;
using InsectClassification  = oak_pkg::msg::InsectClassification;


class YoloRosNode : public rclcpp::Node {

public:
    YoloRosNode() : Node("yolo_detector"),
        img_converter_("camera_frame", true),
        det_converter_("camera_frame", true)
    {
        // Parameters
        this->declare_parameter<std::string>("model_path", "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        this->declare_parameter<std::string>("camera_frame", "camera_frame");
        this->declare_parameter<std::string>("image_topic", "/yolo/image");
        this->declare_parameter<std::string>("detections_topic", "/yolo/detections");
        this->declare_parameter<int>("timer_period_ms", 33);

        std::string model_path       = this->get_parameter("model_path").as_string();
        std::string image_topic      = this->get_parameter("image_topic").as_string();
        std::string detections_topic = this->get_parameter("detections_topic").as_string();
        int timer_period_ms          = this->get_parameter("timer_period_ms").as_int();

        // Publishers
        pub_image_ = this->create_publisher<sensor_msgs::msg::Image>(image_topic, 10);
        pub_det_   = this->create_publisher<vision_msgs::msg::Detection2DArray>(detections_topic, 10);
        pub_class_ = this->create_publisher<InsectClassification>("/yolo/insect_class", 10);

        // OCR service client
        ocr_client_ = this->create_client<OcrReadService>("ocr_classify");

        // DepthAI setup
        setupPipeline(model_path);
        connectCamera();

        // Main loop timer
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(timer_period_ms),
            std::bind(&YoloRosNode::loop, this)
        );
    }

private:

    // Sends cropped image to OCR and publishes final classified result
    void requestOcr(
        const sensor_msgs::msg::Image& crop_msg,
        float bbox_x, float bbox_y,
        float bbox_w, float bbox_h,
        float det_conf)
    {
        if (!ocr_client_->service_is_ready()) {
            RCLCPP_WARN(get_logger(), "OCR service not ready — skipping.");
            return;
        }

        auto request = std::make_shared<OcrReadService::Request>();
        request->image_crop = crop_msg;

        ocr_client_->async_send_request(
            request,
            [this, bbox_x, bbox_y, bbox_w, bbox_h, det_conf]
            (rclcpp::Client<OcrReadService>::SharedFuture future)
            {
                auto resp = future.get();

                RCLCPP_INFO(get_logger(),
                    "OCR result — raw: '%s'  class: %s",
                    resp->raw_text.c_str(),
                    resp->insect_class.c_str());

                // Final structured message
                InsectClassification out;
                out.header.stamp = this->now();
                out.header.frame_id = "camera_frame";

                out.bbox_x = bbox_x;
                out.bbox_y = bbox_y;
                out.bbox_width = bbox_w;
                out.bbox_height = bbox_h;
                out.detection_confidence = det_conf;

                out.raw_ocr_text = resp->raw_text;
                out.insect_class = resp->insect_class;

                pub_class_->publish(out);
            }
        );
    }

    // Build DepthAI pipeline (camera + YOLO)
    void setupPipeline(const std::string& model_path) {
        device_ = std::make_shared<dai::Device>();
        pipeline_ = std::make_shared<dai::Pipeline>(device_);

        auto cam = pipeline_->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        // Load NN model archive
        dai::NNArchive nnArchive(model_path);

        auto detectionNetwork = pipeline_->create<dai::node::DetectionNetwork>();
        detectionNetwork->build(cam, nnArchive);

        // Output queues
        qRgb_ = detectionNetwork->passthrough.createOutputQueue();
        qDet_ = detectionNetwork->out.createOutputQueue();
    }

    // Start streaming
    void connectCamera() {
        pipeline_->start();
    }

    // Main processing loop
    void loop() {
        auto inRgb = qRgb_->tryGet<dai::ImgFrame>();
        auto inDet = qDet_->tryGet<dai::ImgDetections>();

        // RGB frame handling
        if (inRgb) {
            std::deque<sensor_msgs::msg::Image> msgs;
            img_converter_.toRosMsg(inRgb, msgs);

            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp = now();
                msg.header.frame_id = "camera_frame";

                latest_image_msg_ = msg;
                pub_image_->publish(msg);
            }
        }

        // Detection handling
        if (inDet) {
            std::deque<vision_msgs::msg::Detection2DArray> msgs;
            det_converter_.toRosMsg(inDet, msgs);

            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp = now();
                msg.header.frame_id = "camera_frame";

                for (const auto& det : msg.detections) {
                    if (det.results.empty()) continue;

                    const auto& class_id = det.results[0].hypothesis.class_id;
                    double score = det.results[0].hypothesis.score;

                    RCLCPP_INFO(get_logger(), "Detected: %s  conf: %.2f",
                                class_id.c_str(), score);

                    // Only process text detections
                    if (class_id == "text" && latest_image_msg_.has_value()) {
                        try {
                            auto cv_ptr = cv_bridge::toCvCopy(
                                latest_image_msg_.value(), "bgr8");

                            const auto& bbox = det.bbox;

                            // Convert bbox to pixel coordinates
                            int x = bbox.center.position.x - bbox.size_x / 2;
                            int y = bbox.center.position.y - bbox.size_y / 2;
                            int w = bbox.size_x;
                            int h = bbox.size_y;

                            // Clamp to image bounds
                            x = std::max(0, x);
                            y = std::max(0, y);
                            w = std::min(w, cv_ptr->image.cols - x);
                            h = std::min(h, cv_ptr->image.rows - y);

                            if (w > 0 && h > 0) {
                                cv::Mat crop = cv_ptr->image(cv::Rect(x, y, w, h));

                                auto crop_ros_msg = cv_bridge::CvImage(
                                    msg.header, "bgr8", crop).toImageMsg();

                                // Capture values for async OCR call
                                requestOcr(
                                    *crop_ros_msg,
                                    bbox.center.position.x,
                                    bbox.center.position.y,
                                    bbox.size_x,
                                    bbox.size_y,
                                    score
                                );
                            }

                        } catch (const cv_bridge::Exception& e) {
                            RCLCPP_ERROR(get_logger(), "cv_bridge error: %s", e.what());
                        }
                    }
                }

                pub_det_->publish(msg);
            }
        }
    }

    // --- DepthAI ---
    std::shared_ptr<dai::Pipeline> pipeline_;
    std::shared_ptr<dai::Device> device_;
    std::shared_ptr<dai::MessageQueue> qRgb_;
    std::shared_ptr<dai::MessageQueue> qDet_;

    // Converters
    depthai_bridge::ImageConverter img_converter_;
    depthai_bridge::ImgDetectionConverter det_converter_;

    // ROS interfaces
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det_;
    rclcpp::Publisher<InsectClassification>::SharedPtr pub_class_;
    rclcpp::Client<OcrReadService>::SharedPtr ocr_client_;
    rclcpp::TimerBase::SharedPtr timer_;

    // State
    std::optional<sensor_msgs::msg::Image> latest_image_msg_;
};


// Entry point
int main(int argc, char* argv[]) {
    signal(SIGINT,  [](int){ rclcpp::shutdown(); });
    signal(SIGTERM, [](int){ rclcpp::shutdown(); });

    rclcpp::init(argc, argv);
    auto node = std::make_shared<YoloRosNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}