#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/header.hpp"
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
#include <deque>
#include <cmath>
#include <optional>
#include <string>

using OcrReadService = oak_pkg::srv::OcrReadService;

// Pipeline:
// 1. DepthAI runs the camera + YOLO model and returns RGB frames/detections.
// 2. The latest RGB frame is cached so a YOLO "text" box can be cropped.
// 3. Normal insect detections publish directly to final_class_topic.
// 4. Text detections are sent to the Python OCR service asynchronously.
// 5. The OCR response is published to final_class_topic.
// 6. The last final class is re-published periodically so ros2 topic echo is easy to see.
class YoloTextReaderNode : public rclcpp::Node {
public:
    YoloTextReaderNode() : Node("yolo_text_reader"),
        img_converter_("camera_frame", true),
        det_converter_("camera_frame", true)
    {
        loadParameters();
        setupRosInterfaces();
        setupPipeline();
        connectCamera();

        timer_ = create_wall_timer(
            std::chrono::milliseconds(timer_period_ms_),
            std::bind(&YoloTextReaderNode::loop, this)
        );
        republish_timer_ = create_wall_timer(
            std::chrono::milliseconds(final_class_republish_ms_),
            std::bind(&YoloTextReaderNode::republishFinalClass, this)
        );

        RCLCPP_INFO(get_logger(), "YOLO text reader ready. Publishing final classes on '%s'.", final_class_topic_.c_str());
    }

private:
    // Runtime parameters live in config/oak_params.yaml under /yolo_text_reader.
    // These values configure the camera, topics, OCR service name, and throttling.
    void loadParameters()
    {
        declare_parameter<std::string>("model_path", "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        declare_parameter<std::string>("camera_frame", "camera_frame");
        declare_parameter<std::string>("image_topic", "/yolo/image");
        declare_parameter<std::string>("detections_topic", "/yolo/detections");
        declare_parameter<std::string>("final_class_topic", "/final_class");
        declare_parameter<std::string>("ocr_service_name", "ocr_classify");
        declare_parameter<std::string>("text_class_name", "text");
        declare_parameter<int>("timer_period_ms", 33);
        declare_parameter<int>("ocr_min_interval_ms", 500);
        declare_parameter<int>("final_class_republish_ms", 1000);

        model_path_ = get_parameter("model_path").as_string();
        camera_frame_ = get_parameter("camera_frame").as_string();
        image_topic_ = get_parameter("image_topic").as_string();
        detections_topic_ = get_parameter("detections_topic").as_string();
        final_class_topic_ = get_parameter("final_class_topic").as_string();
        ocr_service_name_ = get_parameter("ocr_service_name").as_string();
        text_class_name_ = toLower(get_parameter("text_class_name").as_string());
        timer_period_ms_ = static_cast<int>(get_parameter("timer_period_ms").as_int());
        ocr_min_interval_ms_ = static_cast<int>(get_parameter("ocr_min_interval_ms").as_int());
        final_class_republish_ms_ = static_cast<int>(get_parameter("final_class_republish_ms").as_int());
    }

    void setupRosInterfaces()
    {
        // Publish raw camera RGB frames so other nodes can visualize or inspect the image stream.
        pub_image_ = create_publisher<sensor_msgs::msg::Image>(image_topic_, 10);
        // Publish raw YOLO detections for debugging and visualization.
        pub_det_ = create_publisher<vision_msgs::msg::Detection2DArray>(detections_topic_, 10);
        // Publish the final classification result after direct YOLO or OCR decision.
        pub_class_ = create_publisher<std_msgs::msg::String>(final_class_topic_, 10);

        // Separate callback group lets the OCR response arrive while the camera loop keeps spinning.
        // This is important because the OCR client callback can execute asynchronously.
        ocr_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        ocr_client_ = create_client<OcrReadService>(
            ocr_service_name_,
            rmw_qos_profile_services_default,
            ocr_callback_group_
        );

        if (ocr_client_->wait_for_service(std::chrono::seconds(2))) {
            RCLCPP_INFO(get_logger(), "Connected to OCR service '%s'.", ocr_service_name_.c_str());
        } else {
            RCLCPP_WARN(
                get_logger(),
                "OCR service '%s' is not ready yet. Text detections will be skipped until it appears.",
                ocr_service_name_.c_str()
            );
        }
    }

    void setupPipeline()
    {
        device_ = std::make_shared<dai::Device>();
        pipeline_ = std::make_shared<dai::Pipeline>(device_);

        auto cam = pipeline_->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        dai::NNArchive nn_archive(model_path_);

        auto detection_network = pipeline_->create<dai::node::DetectionNetwork>();
        detection_network->build(cam, nn_archive);

        qRgb_ = detection_network->passthrough.createOutputQueue();
        qDet_ = detection_network->out.createOutputQueue();

        RCLCPP_INFO(get_logger(), "DepthAI pipeline configured with model '%s'.", model_path_.c_str());
    }

    void connectCamera()
    {
        pipeline_->start();
        RCLCPP_INFO(get_logger(), "DepthAI pipeline started.");
    }

    void loop()
    {
        // Main periodic polling loop. This is the heartbeat of the node.
        // DepthAI queues are read without blocking, so the node stays responsive.
        auto in_rgb = qRgb_->tryGet<dai::ImgFrame>();
        auto in_det = qDet_->tryGet<dai::ImgDetections>();

        if (in_rgb) {
            publishImage(in_rgb);
        }

        if (in_det) {
            publishDetections(in_det);
        }
    }

    // Publish the latest RGB frame from the OAK camera.
    // This frame is also cached for later cropping when a text detection appears.
    void publishImage(const std::shared_ptr<dai::ImgFrame>& in_rgb)
    {
        std::deque<sensor_msgs::msg::Image> msgs;
        img_converter_.toRosMsg(in_rgb, msgs);

        if (msgs.empty()) {
            return;
        }

        auto& msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = camera_frame_;

        // Save the latest image so text detections can be cropped from it.
        latest_image_msg_ = msg;
        pub_image_->publish(msg);
    }

    // Publish YOLO detections and optionally trigger OCR for detections labeled as text.
    void publishDetections(const std::shared_ptr<dai::ImgDetections>& in_det)
    {
        std::deque<vision_msgs::msg::Detection2DArray> msgs;
        det_converter_.toRosMsg(in_det, msgs);

        if (msgs.empty()) {
            return;
        }

        auto& msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = camera_frame_;

        if (msg.detections.empty()) {
            RCLCPP_DEBUG(get_logger(), "No YOLO detections.");
            pub_det_->publish(msg);
            return;
        }

        for (size_t i = 0; i < msg.detections.size(); ++i) {
            const dai::ImgDetection* raw_detection = nullptr;
            if (i < in_det->detections.size()) {
                raw_detection = &in_det->detections[i];
            }

            handleDetection(msg.detections[i], msg.header, raw_detection);
        }

        pub_det_->publish(msg);
    }


    // Handle a single YOLO detection.
    // If the detection is a normal insect, publish it immediately.
    // If the detection class is the configured "text" class, crop the image and send it to OCR.
    void handleDetection(
        const vision_msgs::msg::Detection2D& detection,
        const std_msgs::msg::Header& header,
        const dai::ImgDetection* raw_detection)
    {
        if (detection.results.empty()) {
            return;
        }

        const auto& hypothesis = detection.results.front().hypothesis;
        const std::string class_id = hypothesis.class_id;
        const float score = static_cast<float>(hypothesis.score);

        if (toLower(class_id) != text_class_name_) {
            publishFinalClass(class_id, score, "YOLO");
            return;
        }

        // Only the YOLO class named by text_class_name triggers EasyOCR.
        RCLCPP_INFO(get_logger(), "[YOLO] text detected score=%.2f; preparing OCR crop.", score);

        auto crop_msg = makeCropMessage(detection, raw_detection, header);
        if (!crop_msg.has_value()) {
            return;
        }

        requestOcr(crop_msg.value(), score);
    }

    // Create a ROS image message containing only the detection crop.
    // This uses the latest cached camera image, because YOLO detections and RGB frames come from separate queues.
    std::optional<sensor_msgs::msg::Image> makeCropMessage(
        const vision_msgs::msg::Detection2D& detection,
        const dai::ImgDetection* raw_detection,
        const std_msgs::msg::Header& header)
    {
        if (!latest_image_msg_.has_value()) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "Text detected, but no RGB frame has been cached yet."
            );
            return std::nullopt;
        }

        try {
            auto cv_ptr = cv_bridge::toCvCopy(latest_image_msg_.value(), "bgr8");
            const int img_w = cv_ptr->image.cols;
            const int img_h = cv_ptr->image.rows;
            // Prefer raw DepthAI coordinates because they match the NN frame before ROS conversion.
            const cv::Rect crop_rect = raw_detection
                ? clampRawDetectionToImage(*raw_detection, img_w, img_h)
                : clampRosBoxToImage(detection.bbox, img_w, img_h);

            if (crop_rect.width <= 0 || crop_rect.height <= 0) {
                const auto& bbox = detection.bbox;
                if (raw_detection) {
                    RCLCPP_WARN(
                        get_logger(),
                        "Ignoring OCR crop with invalid size. image=%dx%d raw_bbox(xmin=%.3f ymin=%.3f xmax=%.3f ymax=%.3f) ros_bbox(cx=%.3f cy=%.3f sx=%.3f sy=%.3f) crop=(x=%d y=%d w=%d h=%d)",
                        img_w,
                        img_h,
                        raw_detection->xmin,
                        raw_detection->ymin,
                        raw_detection->xmax,
                        raw_detection->ymax,
                        bbox.center.position.x,
                        bbox.center.position.y,
                        bbox.size_x,
                        bbox.size_y,
                        crop_rect.x,
                        crop_rect.y,
                        crop_rect.width,
                        crop_rect.height
                    );
                } else {
                    RCLCPP_WARN(
                        get_logger(),
                        "Ignoring OCR crop with invalid size. image=%dx%d ros_bbox(cx=%.3f cy=%.3f sx=%.3f sy=%.3f) crop=(x=%d y=%d w=%d h=%d)",
                        img_w,
                        img_h,
                        bbox.center.position.x,
                        bbox.center.position.y,
                        bbox.size_x,
                        bbox.size_y,
                        crop_rect.x,
                        crop_rect.y,
                        crop_rect.width,
                        crop_rect.height
                    );
                }
                return std::nullopt;
            }

            cv::Mat crop = cv_ptr->image(crop_rect).clone();

            RCLCPP_INFO(
                get_logger(),
                "[CROP] rect=(x=%d y=%d w=%d h=%d) image=%dx%d encoding=%s size=%zu bytes",
                crop_rect.x,
                crop_rect.y,
                crop_rect.width,
                crop_rect.height,
                img_w,
                img_h,
                cv_ptr->encoding.c_str(),
                crop.total() * crop.elemSize()
            );

            return *cv_bridge::CvImage(header, "bgr8", crop).toImageMsg();
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(get_logger(), "cv_bridge failed while creating OCR crop: %s", e.what());
            return std::nullopt;
        }
    }

    // Convert DepthAI raw detection coordinates to a safe OpenCV crop rectangle.
    cv::Rect clampRawDetectionToImage(const dai::ImgDetection& detection, int img_w, int img_h) const
    {
        return clampCornersToImage(detection.xmin, detection.ymin, detection.xmax, detection.ymax, img_w, img_h);
    }

    // Convert ROS bounding box coordinates to image pixels, handling both normalized and absolute values.
    cv::Rect clampRosBoxToImage(const vision_msgs::msg::BoundingBox2D& bbox, int img_w, int img_h) const
    {
        double cx = bbox.center.position.x;
        double cy = bbox.center.position.y;
        double sx = bbox.size_x;
        double sy = bbox.size_y;

        if (sx <= 1.0 && sy <= 1.0) {
            if (cx <= 1.5 && cy <= 1.5) {
                cx *= img_w;
                cy *= img_h;
            }
            sx *= img_w;
            sy *= img_h;
        }

        return clampCornersToImage(
            cx - sx / 2.0,
            cy - sy / 2.0,
            cx + sx / 2.0,
            cy + sy / 2.0,
            img_w,
            img_h
        );
    }

    // Ensure the crop rectangle is valid and clamped inside the image bounds.
    cv::Rect clampCornersToImage(double x_min, double y_min, double x_max, double y_max, int img_w, int img_h) const
    {
        // DepthAI can report normalized 0..1 boxes; convert those to pixels.
        if (x_min <= 1.5 && y_min <= 1.5 && x_max <= 1.5 && y_max <= 1.5) {
            x_min *= img_w;
            x_max *= img_w;
            y_min *= img_h;
            y_max *= img_h;
        }

        const double left = std::min(x_min, x_max);
        const double right = std::max(x_min, x_max);
        const double top = std::min(y_min, y_max);
        const double bottom = std::max(y_min, y_max);

        int x = static_cast<int>(std::floor(left));
        int y = static_cast<int>(std::floor(top));
        int x2 = static_cast<int>(std::ceil(right));
        int y2 = static_cast<int>(std::ceil(bottom));

        x = std::clamp(x, 0, img_w);
        y = std::clamp(y, 0, img_h);
        x2 = std::clamp(x2, 0, img_w);
        y2 = std::clamp(y2, 0, img_h);

        return cv::Rect(x, y, std::max(0, x2 - x), std::max(0, y2 - y));
    }

    // Send an image crop containing text to the OCR service using an async request.
    // The callback will publish the service response later once the OCR node returns.
    void requestOcr(const sensor_msgs::msg::Image& crop_msg, float detection_score)
    {
        if (!ocr_client_->service_is_ready()) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "OCR service '%s' is not ready; skipping text crop.",
                ocr_service_name_.c_str()
            );
            return;
        }

        if (ocr_in_flight_.load()) {
            RCLCPP_DEBUG(get_logger(), "OCR request already in flight; skipping this text crop.");
            return;
        }

        // EasyOCR is slower than the camera, so throttle repeated crops of the same text.
        const auto now_time = std::chrono::steady_clock::now();
        if (last_ocr_request_time_.has_value() &&
            now_time - last_ocr_request_time_.value() < std::chrono::milliseconds(ocr_min_interval_ms_)) {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000, "OCR throttle active; skipping crop.");
            return;
        }

        auto request = std::make_shared<OcrReadService::Request>();
        request->image_crop = crop_msg;

        RCLCPP_INFO(
            get_logger(),
            "[OCR SEND] image w=%d h=%d step=%d encoding=%s data_size=%zu",
            request->image_crop.width,
            request->image_crop.height,
            request->image_crop.step,
            request->image_crop.encoding.c_str(),
            request->image_crop.data.size()
        );

        ocr_in_flight_.store(true);
        last_ocr_request_time_ = now_time;

        RCLCPP_INFO(get_logger(), "[OCR] request sent score=%.2f.", detection_score);
        ocr_client_->async_send_request(
            request,
            [this, detection_score](rclcpp::Client<OcrReadService>::SharedFuture future) {
                ocr_in_flight_.store(false);

                try {
                    const auto response = future.get();
                    RCLCPP_INFO(
                        get_logger(),
                        "[OCR] raw='%s' class='%s'.",
                        response->raw_text.c_str(),
                        response->insect_class.c_str()
                    );
                    publishFinalClass(response->insect_class, detection_score, "OCR");
                } catch (const std::exception& e) {
                    RCLCPP_ERROR(get_logger(), "OCR request failed: %s", e.what());
                }
            }
        );
    }

    std_msgs::msg::String makeFinalClassMessage(const std::string& class_id) const
    {
        // Keep final_class easy to compare from the terminal and downstream nodes.
        std::string normalized = class_id;
        std::transform(normalized.begin(), normalized.end(), normalized.begin(),
            [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

        std_msgs::msg::String class_msg;
        class_msg.data = normalized;
        return class_msg;
    }

    void publishFinalClass(const std::string& class_id, float confidence, const std::string& source)
    {
        // TODO: add LED/depth response logic here.
        // This is the best place to react to the final detected class.
        // Example uses:
        //  - choose an LED color based on the detected class (BEE -> yellow, BUTTERFLY -> blue, LADYBUG -> red)
        //  - use depth data if available to decide whether the object is close enough for a real-time alert
        //  - trigger external hardware or a GPIO command based on class and depth
        // If you have a depth topic, subscribe separately and store the latest depth value,
        // then use it here together with `class_id` and `confidence`.

        last_final_class_msg_ = makeFinalClassMessage(class_id);

        RCLCPP_INFO(
            get_logger(),
            "[%s] publishing '%s' to %s confidence=%.2f",
            source.c_str(),
            last_final_class_msg_.value().data.c_str(),
            final_class_topic_.c_str(),
            confidence
        );

        pub_class_->publish(last_final_class_msg_.value());
    }

    void republishFinalClass()
    {
        // Makes `/final_class` visible even if `ros2 topic echo` starts after the OCR event.
        if (last_final_class_msg_.has_value()) {
            pub_class_->publish(last_final_class_msg_.value());
        }
    }

    static std::string toLower(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }

    std::shared_ptr<dai::Pipeline> pipeline_;
    std::shared_ptr<dai::Device> device_;
    std::shared_ptr<dai::MessageQueue> qRgb_;
    std::shared_ptr<dai::MessageQueue> qDet_;

    depthai_bridge::ImageConverter img_converter_;
    depthai_bridge::ImgDetectionConverter det_converter_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_class_;
    rclcpp::Client<OcrReadService>::SharedPtr ocr_client_;
    rclcpp::CallbackGroup::SharedPtr ocr_callback_group_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr republish_timer_;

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
