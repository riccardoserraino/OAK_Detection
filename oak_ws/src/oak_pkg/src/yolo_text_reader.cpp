#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/string.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "cv_bridge/cv_bridge.h"
#include "oak_pkg/srv/ocr_read_service.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cctype>
#include <cmath>
#include <deque>
#include <optional>
#include <string>

using OcrReadService = oak_pkg::srv::OcrReadService;

class YoloTextReaderNode : public rclcpp::Node {
public:
    YoloTextReaderNode()
    : Node("yolo_text_reader"), img_converter_("camera_frame", true), det_converter_("camera_frame", true)
    {
        loadParameters();
        setupRosInterfaces();
        setupPipeline();

        timer_ = create_wall_timer(std::chrono::milliseconds(timer_period_ms_), [this]() { loop(); });
        republish_timer_ = create_wall_timer(std::chrono::milliseconds(final_class_republish_ms_), [this]() { republishFinalClass(); });

        RCLCPP_INFO(get_logger(), "YOLO-OCR stack ready on '%s'.", final_class_topic_.c_str());
    }

private:
    // ========== INITIALIZATION ==========
    void loadParameters()
    {
        declare_parameter<std::string>("model_path", "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        declare_parameter<std::string>("camera_frame", "camera_frame");
        declare_parameter<std::string>("image_topic", "/yolo/image");
        declare_parameter<std::string>("detections_topic", "/yolo/detections");
        declare_parameter<std::string>("final_class_topic", "/final_class");
        declare_parameter<std::string>("ocr_service_name", "ocr_classify");
        declare_parameter<std::string>("text_class_name", "TEXT");
        declare_parameter<int>("timer_period_ms", 33);
        declare_parameter<int>("ocr_min_interval_ms", 500);
        declare_parameter<int>("final_class_republish_ms", 1000);

        model_path_ = get_parameter("model_path").as_string();
        camera_frame_ = get_parameter("camera_frame").as_string();
        image_topic_ = get_parameter("image_topic").as_string();
        detections_topic_ = get_parameter("detections_topic").as_string();
        final_class_topic_ = get_parameter("final_class_topic").as_string();
        ocr_service_name_ = get_parameter("ocr_service_name").as_string();
        text_class_name_ = get_parameter("text_class_name").as_string();
        timer_period_ms_ = get_parameter("timer_period_ms").as_int();
        ocr_min_interval_ms_ = get_parameter("ocr_min_interval_ms").as_int();
        final_class_republish_ms_ = get_parameter("final_class_republish_ms").as_int();
    }

    void setupRosInterfaces()
    {
        // Publishers: raw camera frames, YOLO detections, final classification result
        pub_image_ = create_publisher<sensor_msgs::msg::Image>(image_topic_, 10);
        pub_det_ = create_publisher<vision_msgs::msg::Detection2DArray>(detections_topic_, 10);
        pub_class_ = create_publisher<std_msgs::msg::String>(final_class_topic_, 10);

        // Async OCR client in separate callback group to avoid blocking the main loop
        ocr_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        ocr_client_ = create_client<OcrReadService>(ocr_service_name_, rmw_qos_profile_services_default, ocr_callback_group_);
        if (!ocr_client_->wait_for_service(std::chrono::seconds(2))) {
            RCLCPP_WARN(get_logger(), "OCR service '%s' is not ready; text detections will be skipped.", ocr_service_name_.c_str());
        }
    }

    void setupPipeline()
    {
        // Initialize DepthAI device and pipeline
        device_ = std::make_shared<dai::Device>();
        pipeline_ = std::make_shared<dai::Pipeline>(device_);

        // Camera + YOLO detection network
        auto cam = pipeline_->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);
        dai::NNArchive nn_archive(model_path_);
        auto detection_network = pipeline_->create<dai::node::DetectionNetwork>();
        detection_network->build(cam, nn_archive);

        // Output queues: RGB frames and detections
        qRgb_ = detection_network->passthrough.createOutputQueue();
        qDet_ = detection_network->out.createOutputQueue();

        // Start streaming
        pipeline_->start();
    }

    // ========== MAIN CAM LOOP ==========
    void loop()
    {
        if (auto rgb = qRgb_->tryGet<dai::ImgFrame>()) {
            publishImage(rgb);
        }
        if (auto detections = qDet_->tryGet<dai::ImgDetections>()) {
            publishDetections(detections);
        }
    }

    void publishImage(const std::shared_ptr<dai::ImgFrame>& frame)
    {
        std::deque<sensor_msgs::msg::Image> msgs;
        img_converter_.toRosMsg(frame, msgs);
        if (msgs.empty()) {
            return;
        }

        auto msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = camera_frame_;
        latest_image_msg_ = msg;  // Cache for OCR crop extraction
        pub_image_->publish(msg);
    }

    void publishDetections(const std::shared_ptr<dai::ImgDetections>& detections)
    {
        std::deque<vision_msgs::msg::Detection2DArray> msgs;
        det_converter_.toRosMsg(detections, msgs);
        if (msgs.empty()) {
            return;
        }

        auto msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = camera_frame_;

        // Process each detection
        for (size_t i = 0; i < msg.detections.size(); ++i) {
            const auto* raw_detection = (i < detections->detections.size()) ? &detections->detections[i] : nullptr;
            handleDetection(msg.detections[i], msg.header, raw_detection);
        }

        pub_det_->publish(msg);
    }

    // ========== DETECTION HANDLING ==========
    void handleDetection(const vision_msgs::msg::Detection2D& detection,
                         const std_msgs::msg::Header& header,
                         const dai::ImgDetection* raw_detection)
    {
        if (detection.results.empty()) {
            return;
        }

        const auto& hypothesis = detection.results.front().hypothesis;
        const std::string class_id = hypothesis.class_id;

        RCLCPP_DEBUG(get_logger(), "[YOLO] detected class='%s' score=%.3f",
            class_id.c_str(), static_cast<double>(hypothesis.score));

        // Direct YOLO classification
        if (class_id != text_class_name_) {
            publishFinalClass(class_id);
            return;
        }

        // Text detected: send to OCR for fine-grained classification
        if (auto crop = makeCropImage(detection, raw_detection, header)) {
            requestOcr(*crop);
        } else {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "OCR crop unavailable for text detection; skipping OCR.");
        }
    }
    
    // ========== OCR CROP EXTRACTION ==========
    std::optional<sensor_msgs::msg::Image> makeCropImage(
        const vision_msgs::msg::Detection2D& detection,
        const dai::ImgDetection* raw_detection,
        const std_msgs::msg::Header& header)
    {
        if (!latest_image_msg_) {
            return std::nullopt;
        }

        try {
            auto cv_ptr = cv_bridge::toCvCopy(*latest_image_msg_, "bgr8");
            const int width = cv_ptr->image.cols;
            const int height = cv_ptr->image.rows;

            // Use raw DepthAI coords if available (same NN frame), else ROS bbox
            const cv::Rect crop_rect = raw_detection
                ? cropRect(raw_detection->xmin, raw_detection->ymin, raw_detection->xmax, raw_detection->ymax, width, height)
                : rosRect(detection.bbox, width, height);

            if (crop_rect.width <= 0 || crop_rect.height <= 0) {
                return std::nullopt;
            }

            cv::Mat crop = cv_ptr->image(crop_rect).clone();
            return *cv_bridge::CvImage(header, "bgr8", crop).toImageMsg();
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(get_logger(), "cv_bridge failed creating OCR crop: %s", e.what());
            return std::nullopt;
        }
    }

    cv::Rect rosRect(const vision_msgs::msg::BoundingBox2D& bbox, int width, int height) const
    {
        double cx = bbox.center.position.x;
        double cy = bbox.center.position.y;
        double sx = bbox.size_x;
        double sy = bbox.size_y;
        if (sx <= 1.0 && sy <= 1.0) {
            if (cx <= 1.5 && cy <= 1.5) {
                cx *= width;
                cy *= height;
            }
            sx *= width;
            sy *= height;
        }
        return cropRect(cx - sx / 2.0, cy - sy / 2.0, cx + sx / 2.0, cy + sy / 2.0, width, height);
    }

    cv::Rect cropRect(double x_min, double y_min, double x_max, double y_max, int width, int height) const
    {
        // Handle normalized (0..1) vs pixel coords
        if (x_min <= 1.5 && y_min <= 1.5 && x_max <= 1.5 && y_max <= 1.5) {
            x_min *= width;
            x_max *= width;
            y_min *= height;
            y_max *= height;
        }

        const double left = std::min(x_min, x_max);
        const double top = std::min(y_min, y_max);
        const double right = std::max(x_min, x_max);
        const double bottom = std::max(y_min, y_max);

        const int x = std::clamp(static_cast<int>(std::floor(left)), 0, width);
        const int y = std::clamp(static_cast<int>(std::floor(top)), 0, height);
        const int x2 = std::clamp(static_cast<int>(std::ceil(right)), 0, width);
        const int y2 = std::clamp(static_cast<int>(std::ceil(bottom)), 0, height);
        return cv::Rect(x, y, std::max(0, x2 - x), std::max(0, y2 - y));
    }

    // ========== OCR INTEGRATION ==========
    void requestOcr(const sensor_msgs::msg::Image& crop_msg)
    {
        if (!ocr_client_->service_is_ready()) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "OCR service '%s' not ready; skipping OCR request.",
                ocr_service_name_.c_str());
            return;
        }

        if (ocr_in_flight_.load()) {
            RCLCPP_DEBUG(get_logger(), "OCR request already in flight; skipping this text crop.");
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        if (last_ocr_request_time_ && now - *last_ocr_request_time_ < std::chrono::milliseconds(ocr_min_interval_ms_)) {
            RCLCPP_DEBUG(get_logger(), "OCR throttled; skipping duplicate request.");
            return;
        }

        auto request = std::make_shared<OcrReadService::Request>();
        request->image_crop = crop_msg;
        ocr_in_flight_.store(true);
        last_ocr_request_time_ = now;

        RCLCPP_INFO(get_logger(), "Sending OCR request to '%s'.", ocr_service_name_.c_str());
        ocr_client_->async_send_request(request, [this](rclcpp::Client<OcrReadService>::SharedFuture future) {
            ocr_in_flight_.store(false);
            try {
                const auto response = future.get();
                RCLCPP_INFO(get_logger(), "OCR response insect_class='%s' raw_text='%s'",
                    response->insect_class.c_str(), response->raw_text.c_str());
                publishFinalClass(response->insect_class);
            } catch (const std::exception& e) {
                RCLCPP_ERROR(get_logger(), "OCR request failed: %s", e.what());
            }
        });
    }

    // ========== CLASSIFICATION OUTPUT ==========
    std_msgs::msg::String makeFinalClassMessage(const std::string& class_id) const
    {
    std_msgs::msg::String msg;
    msg.data = class_id;
    return msg;
    }

    void controlLED(const std::string& class_id)
    {
        if (class_id == "BEE") {
            // Set LED to yellow
        } else if (class_id == "BUTTERFLY") {
            // Set LED to blue
        } else if (class_id == "LADYBUG") {
            // Set LED to red
        }
    }

    void publishFinalClass(const std::string& class_id)
    {
        last_final_class_msg_ = makeFinalClassMessage(class_id);
        pub_class_->publish(*last_final_class_msg_);
        controlLED(class_id);
    }

    void republishFinalClass()
    {
        // Resend last classification periodically so latecomers can see it.
        if (last_final_class_msg_) {
            pub_class_->publish(*last_final_class_msg_);
            controlLED(last_final_class_msg_->data);
        }
    }

    // ========== MEMBERS ==========
    // DepthAI pipeline and queues
    std::shared_ptr<dai::Pipeline> pipeline_;
    std::shared_ptr<dai::Device> device_;
    std::shared_ptr<dai::MessageQueue> qRgb_;
    std::shared_ptr<dai::MessageQueue> qDet_;

    // Message converters
    depthai_bridge::ImageConverter img_converter_;
    depthai_bridge::ImgDetectionConverter det_converter_;

    // ROS publishers and client
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_class_;
    rclcpp::Client<OcrReadService>::SharedPtr ocr_client_;
    rclcpp::CallbackGroup::SharedPtr ocr_callback_group_;

    // Timers
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr republish_timer_;

    // Configuration parameters
    std::string model_path_;
    std::string camera_frame_;
    std::string image_topic_;
    std::string detections_topic_;
    std::string final_class_topic_;
    std::string ocr_service_name_;
    std::string text_class_name_;
    int timer_period_ms_;
    int ocr_min_interval_ms_;
    int final_class_republish_ms_;

    // State
    std::optional<sensor_msgs::msg::Image> latest_image_msg_;
    std::optional<std_msgs::msg::String> last_final_class_msg_;
    std::atomic_bool ocr_in_flight_{false};
    std::optional<std::chrono::steady_clock::time_point> last_ocr_request_time_;
};

int main(int argc, char* argv[])
{
    signal(SIGINT, [](int) { rclcpp::shutdown(); });
    signal(SIGTERM, [](int) { rclcpp::shutdown(); });

    rclcpp::init(argc, argv);
    rclcpp::executors::MultiThreadedExecutor executor;
    auto node = std::make_shared<YoloTextReaderNode>();
    executor.add_node(node);
    executor.spin();
    rclcpp::shutdown();
    return 0;
}
