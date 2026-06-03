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
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

using OcrReadService = oak_pkg::srv::OcrReadService;

struct CameraInstance {
    std::string name;
    std::string mxid;
    std::string frame_id;

    std::shared_ptr<dai::Device> device;
    std::shared_ptr<dai::Pipeline> pipeline;
    std::shared_ptr<dai::MessageQueue> qRgb;
    std::shared_ptr<dai::MessageQueue> qDet;
    std::shared_ptr<dai::MessageQueue> qDepth;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_image;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_depth;

    std::unique_ptr<depthai_bridge::ImageConverter> img_converter;
    std::unique_ptr<depthai_bridge::ImgDetectionConverter> det_converter;
    std::unique_ptr<depthai_bridge::ImageConverter> depth_converter;

    std::optional<sensor_msgs::msg::Image> latest_image_msg;
    std::atomic_bool ocr_in_flight{false};
    std::optional<std::chrono::steady_clock::time_point> last_ocr_request_time;
};

class DualCamYoloOcrNode : public rclcpp::Node {
public:
    DualCamYoloOcrNode() : Node("yolo_ocr_dual")
    {
        loadParameters();
        setupRosInterfaces();
        setupCamera(cam_[0], "cam0", cam0_mxid_);
        setupCamera(cam_[1], "cam1", cam1_mxid_);

        timer_ = create_wall_timer(std::chrono::milliseconds(timer_period_ms_), [this]() { loop(); });
        republish_timer_ = create_wall_timer(std::chrono::milliseconds(final_class_republish_ms_),
            [this]() { republishFinalClass(); });

        RCLCPP_INFO(get_logger(), "Dual-camera YOLO-OCR node ready.");
    }

private:
    void loadParameters()
    {
        declare_parameter<std::string>("model_path", "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        declare_parameter<std::string>("cam0_mxid", "18443010017A3CF500");
        declare_parameter<std::string>("cam1_mxid", "18443010118E46F500");
        declare_parameter<std::string>("final_class_topic", "/final_class");
        declare_parameter<std::string>("ocr_service_name", "ocr_classify");
        declare_parameter<std::string>("text_class_name", "TEXT");
        declare_parameter<int>("timer_period_ms", 33);
        declare_parameter<int>("ocr_min_interval_ms", 700);
        declare_parameter<int>("final_class_republish_ms", 1000);

        model_path_ = get_parameter("model_path").as_string();
        cam0_mxid_ = get_parameter("cam0_mxid").as_string();
        cam1_mxid_ = get_parameter("cam1_mxid").as_string();
        final_class_topic_ = get_parameter("final_class_topic").as_string();
        ocr_service_name_ = get_parameter("ocr_service_name").as_string();
        text_class_name_ = get_parameter("text_class_name").as_string();
        timer_period_ms_ = static_cast<int>(get_parameter("timer_period_ms").as_int());
        ocr_min_interval_ms_ = static_cast<int>(get_parameter("ocr_min_interval_ms").as_int());
        final_class_republish_ms_ = static_cast<int>(get_parameter("final_class_republish_ms").as_int());
    }

    void setupRosInterfaces()
    {
        pub_class_ = create_publisher<std_msgs::msg::String>(final_class_topic_, 10);

        ocr_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        ocr_client_ = create_client<OcrReadService>(
            ocr_service_name_, rmw_qos_profile_services_default, ocr_callback_group_);

        if (!ocr_client_->wait_for_service(std::chrono::seconds(2))) {
            RCLCPP_WARN(get_logger(), "OCR service '%s' is not ready; text detections will be skipped.",
                ocr_service_name_.c_str());
        }
    }

    void setupCamera(CameraInstance& c, const std::string& name, const std::string& mxid)
    {
        c.name = name;
        c.mxid = mxid;
        c.frame_id = name + "_frame";

        if (mxid.empty()) {
            c.device = std::make_shared<dai::Device>();
            RCLCPP_WARN(get_logger(), "[%s] mxid not specified, using first available DepthAI device.",
                name.c_str());
        } else {
            dai::DeviceInfo info(mxid);
            c.device = std::make_shared<dai::Device>(info);
        }

        c.pipeline = std::make_shared<dai::Pipeline>(c.device);

        auto cam = c.pipeline->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        auto mono_left = c.pipeline->create<dai::node::Camera>();
        auto mono_right = c.pipeline->create<dai::node::Camera>();
        mono_left->build(dai::CameraBoardSocket::CAM_B);
        mono_right->build(dai::CameraBoardSocket::CAM_C);

        auto stereo = c.pipeline->create<dai::node::StereoDepth>();
        mono_left->requestFullResolutionOutput()->link(stereo->left);
        mono_right->requestFullResolutionOutput()->link(stereo->right);
        stereo->setDefaultProfilePreset(dai::node::StereoDepth::PresetMode::FAST_ACCURACY);
        stereo->setRectification(true);
        stereo->setLeftRightCheck(true);
        stereo->setExtendedDisparity(false);
        stereo->setSubpixel(true);
        stereo->initialConfig->setMedianFilter(dai::StereoDepthConfig::MedianFilter::MEDIAN_OFF);
        stereo->initialConfig->postProcessing.decimationFilter.decimationMode =
            dai::StereoDepthConfig::PostProcessing::DecimationFilter::DecimationMode::PIXEL_SKIPPING;
        stereo->initialConfig->postProcessing.speckleFilter.enable = true;
        stereo->initialConfig->postProcessing.speckleFilter.speckleRange = 12;
        stereo->initialConfig->postProcessing.thresholdFilter.minRange = 600;
        stereo->initialConfig->postProcessing.thresholdFilter.maxRange = 10000;

        dai::NNArchive nn_archive(model_path_);
        auto detection_network = c.pipeline->create<dai::node::DetectionNetwork>();
        detection_network->build(cam, nn_archive);

        c.qRgb = detection_network->passthrough.createOutputQueue();
        c.qDet = detection_network->out.createOutputQueue();
        c.qDepth = stereo->depth.createOutputQueue();

        const std::string ns = "/" + name;
        c.pub_image = create_publisher<sensor_msgs::msg::Image>(ns + "/image", 10);
        c.pub_det = create_publisher<vision_msgs::msg::Detection2DArray>(ns + "/detections", 10);
        c.pub_depth = create_publisher<sensor_msgs::msg::Image>(ns + "/depth", 10);

        c.img_converter = std::make_unique<depthai_bridge::ImageConverter>(c.frame_id, true);
        c.det_converter = std::make_unique<depthai_bridge::ImgDetectionConverter>(c.frame_id, true);
        c.depth_converter = std::make_unique<depthai_bridge::ImageConverter>(c.frame_id, true);

        c.pipeline->start();
        RCLCPP_INFO(get_logger(), "[%s] Pipeline started. Topics: %s/image, %s/detections, %s/depth",
            name.c_str(), ns.c_str(), ns.c_str(), ns.c_str());
    }

    void loop()
    {
        for (auto& c : cam_) {
            processCamera(c);
        }
    }

    void processCamera(CameraInstance& c)
    {
        if (auto rgb = c.qRgb->tryGet<dai::ImgFrame>()) {
            publishImage(c, rgb);
        }

        if (auto detections = c.qDet->tryGet<dai::ImgDetections>()) {
            publishDetections(c, detections);
        }

        if (auto depth = c.qDepth->tryGet<dai::ImgFrame>()) {
            publishDepth(c, depth);
        }
    }

    void publishImage(CameraInstance& c, const std::shared_ptr<dai::ImgFrame>& frame)
    {
        std::deque<sensor_msgs::msg::Image> msgs;
        c.img_converter->toRosMsg(frame, msgs);
        if (msgs.empty()) {
            return;
        }

        auto msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = c.frame_id;
        c.latest_image_msg = msg;
        c.pub_image->publish(msg);
    }

    void publishDetections(CameraInstance& c, const std::shared_ptr<dai::ImgDetections>& detections)
    {
        std::deque<vision_msgs::msg::Detection2DArray> msgs;
        c.det_converter->toRosMsg(detections, msgs);
        if (msgs.empty()) {
            return;
        }

        auto msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = c.frame_id;

        for (size_t i = 0; i < msg.detections.size(); ++i) {
            const auto* raw_detection = (i < detections->detections.size()) ? &detections->detections[i] : nullptr;
            handleDetection(c, msg.detections[i], msg.header, raw_detection);
        }

        c.pub_det->publish(msg);
    }

    void publishDepth(CameraInstance& c, const std::shared_ptr<dai::ImgFrame>& frame)
    {
        std::deque<sensor_msgs::msg::Image> msgs;
        c.depth_converter->toRosMsg(frame, msgs);
        if (msgs.empty()) {
            return;
        }

        auto msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = c.frame_id;
        c.pub_depth->publish(msg);
    }

    void handleDetection(CameraInstance& c,
                         const vision_msgs::msg::Detection2D& detection,
                         const std_msgs::msg::Header& header,
                         const dai::ImgDetection* raw_detection)
    {
        if (detection.results.empty()) {
            return;
        }

        const auto& hypothesis = detection.results.front().hypothesis;
        const std::string class_id = hypothesis.class_id;

        RCLCPP_DEBUG(get_logger(), "[%s] detected class='%s' score=%.3f",
            c.name.c_str(), class_id.c_str(), static_cast<double>(hypothesis.score));

        if (!sameClass(class_id, text_class_name_)) {
            publishFinalClass(class_id, c.name);
            return;
        }

        if (auto crop = makeCropImage(c, detection, raw_detection, header)) {
            requestOcr(c, *crop);
        } else {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[%s] OCR crop unavailable for text detection; skipping OCR.", c.name.c_str());
        }
    }

    std::optional<sensor_msgs::msg::Image> makeCropImage(CameraInstance& c,
                                                         const vision_msgs::msg::Detection2D& detection,
                                                         const dai::ImgDetection* raw_detection,
                                                         const std_msgs::msg::Header& header)
    {
        if (!c.latest_image_msg) {
            return std::nullopt;
        }

        try {
            auto cv_ptr = cv_bridge::toCvCopy(*c.latest_image_msg, "bgr8");
            const int width = cv_ptr->image.cols;
            const int height = cv_ptr->image.rows;

            const cv::Rect crop_rect = raw_detection
                ? cropRect(raw_detection->xmin, raw_detection->ymin, raw_detection->xmax, raw_detection->ymax, width, height)
                : rosRect(detection.bbox, width, height);

            if (crop_rect.width <= 0 || crop_rect.height <= 0) {
                return std::nullopt;
            }

            cv::Mat crop = cv_ptr->image(crop_rect).clone();
            return *cv_bridge::CvImage(header, "bgr8", crop).toImageMsg();
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(get_logger(), "[%s] cv_bridge failed creating OCR crop: %s",
                c.name.c_str(), e.what());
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

    void requestOcr(CameraInstance& c, const sensor_msgs::msg::Image& crop_msg)
    {
        if (!ocr_client_->service_is_ready()) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "OCR service '%s' not ready; skipping OCR request.", ocr_service_name_.c_str());
            return;
        }

        if (c.ocr_in_flight.load()) {
            RCLCPP_DEBUG(get_logger(), "[%s] OCR request already in flight; skipping this text crop.",
                c.name.c_str());
            return;
        }

        const auto steady_now = std::chrono::steady_clock::now();
        if (c.last_ocr_request_time &&
            steady_now - *c.last_ocr_request_time < std::chrono::milliseconds(ocr_min_interval_ms_)) {
            RCLCPP_DEBUG(get_logger(), "[%s] OCR throttled; skipping duplicate request.", c.name.c_str());
            return;
        }

        auto request = std::make_shared<OcrReadService::Request>();
        request->image_crop = crop_msg;
        c.ocr_in_flight.store(true);
        c.last_ocr_request_time = steady_now;
        const std::string camera_name = c.name;

        RCLCPP_INFO(get_logger(), "[%s] Sending OCR request to '%s'.",
            camera_name.c_str(), ocr_service_name_.c_str());

        ocr_client_->async_send_request(request,
            [this, camera_name](rclcpp::Client<OcrReadService>::SharedFuture future) {
                CameraInstance* camera = cameraByName(camera_name);
                if (camera) {
                    camera->ocr_in_flight.store(false);
                }

                try {
                    const auto response = future.get();
                    RCLCPP_INFO(get_logger(), "[%s] OCR response insect_class='%s' raw_text='%s'",
                        camera_name.c_str(), response->insect_class.c_str(), response->raw_text.c_str());
                    publishFinalClass(response->insect_class, camera_name);
                } catch (const std::exception& e) {
                    RCLCPP_ERROR(get_logger(), "[%s] OCR request failed: %s", camera_name.c_str(), e.what());
                }
            });
    }

    CameraInstance* cameraByName(const std::string& name)
    {
        for (auto& c : cam_) {
            if (c.name == name) {
                return &c;
            }
        }
        return nullptr;
    }

    void publishFinalClass(const std::string& class_id, const std::string& camera_name)
    {
        std_msgs::msg::String msg;
        msg.data = class_id;

        {
            std::lock_guard<std::mutex> lock(final_class_mutex_);
            last_final_class_msg_ = msg;
        }

        RCLCPP_INFO(get_logger(), "[%s] final_class='%s'", camera_name.c_str(), class_id.c_str());
        pub_class_->publish(msg);
        controlLED(class_id);
    }

    void republishFinalClass()
    {
        std::optional<std_msgs::msg::String> msg;
        {
            std::lock_guard<std::mutex> lock(final_class_mutex_);
            msg = last_final_class_msg_;
        }

        if (msg) {
            pub_class_->publish(*msg);
            controlLED(msg->data);
        }
    }

    void controlLED(const std::string& class_id)
    {
        const std::string value = toUpper(class_id);
        if (value == "BEE") {
            // Set LED to yellow.
        } else if (value == "BUTTERFLY") {
            // Set LED to blue.
        } else if (value == "LADYBUG") {
            // Set LED to red.
        }
    }

    bool sameClass(const std::string& lhs, const std::string& rhs) const
    {
        return toUpper(lhs) == toUpper(rhs);
    }

    static std::string toUpper(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return value;
    }

    CameraInstance cam_[2];

    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_class_;
    rclcpp::Client<OcrReadService>::SharedPtr ocr_client_;
    rclcpp::CallbackGroup::SharedPtr ocr_callback_group_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr republish_timer_;

    std::string model_path_;
    std::string cam0_mxid_;
    std::string cam1_mxid_;
    std::string final_class_topic_;
    std::string ocr_service_name_;
    std::string text_class_name_;
    int timer_period_ms_;
    int ocr_min_interval_ms_;
    int final_class_republish_ms_;

    std::mutex final_class_mutex_;
    std::optional<std_msgs::msg::String> last_final_class_msg_;
};

int main(int argc, char* argv[])
{
    signal(SIGINT, [](int) { rclcpp::shutdown(); });
    signal(SIGTERM, [](int) { rclcpp::shutdown(); });

    rclcpp::init(argc, argv);
    rclcpp::executors::MultiThreadedExecutor executor;
    auto node = std::make_shared<DualCamYoloOcrNode>();
    executor.add_node(node);
    executor.spin();
    rclcpp::shutdown();
    return 0;
}
