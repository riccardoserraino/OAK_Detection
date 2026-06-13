#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/header.hpp"
#include "std_msgs/msg/string.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <cstdlib>
#include <sstream>
#include <cctype>

struct CameraInstance {
    std::string name;
    std::string mxid;

    std::shared_ptr<dai::Device> device;
    std::shared_ptr<dai::Pipeline> pipeline;
    std::shared_ptr<dai::MessageQueue> qRgb;
    std::shared_ptr<dai::MessageQueue> qDet;
};

class YoloDetectorFinalNode : public rclcpp::Node {
public:
    YoloDetectorFinalNode()
    : Node("yolo_detector_final")
    {
        loadParameters();
        setupCamera(cameras_[0], "cam0", cam0_mxid_);
        setupCamera(cameras_[1], "cam1", cam1_mxid_);
        startTimer();

        RCLCPP_INFO(get_logger(), "YOLO detector final ready with both cameras initialized.");
    }

private:
    void loadParameters()
    {
        declare_parameter<std::string>("model_path", "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        declare_parameter<std::string>("cam0_mxid", "18443010017A3CF500");
        declare_parameter<std::string>("cam1_mxid", "18443010118E46F500");
        declare_parameter<double>("bbox_area_threshold", 5000.0);
        declare_parameter<int>("timer_period_ms", 33);
        declare_parameter<std::string>("led_matrix_url", "http://192.168.0.101:5000");
        declare_parameter<bool>("led_matrix_enabled", true);
        declare_parameter<double>("led_display_time", 0.25);
        declare_parameter<double>("led_wait_time", 0.1);
        declare_parameter<std::string>("led_mode", "text");
        declare_parameter<double>("detection_confidence_threshold", 0.65);

        model_path_ = get_parameter("model_path").as_string();
        cam0_mxid_ = get_parameter("cam0_mxid").as_string();
        cam1_mxid_ = get_parameter("cam1_mxid").as_string();
        bbox_area_threshold_ = get_parameter("bbox_area_threshold").as_double();
        timer_period_ms_ = static_cast<int>(get_parameter("timer_period_ms").as_int());

        bbox_area_threshold_ = std::max(0.0, bbox_area_threshold_);
        timer_period_ms_ = std::max(1, timer_period_ms_);

        // LED matrix parameters
        led_matrix_url_ = get_parameter("led_matrix_url").as_string();
        led_matrix_enabled_ = get_parameter("led_matrix_enabled").as_bool();
        led_display_time_ = get_parameter("led_display_time").as_double();
        led_wait_time_ = get_parameter("led_wait_time").as_double();
        led_mode_ = get_parameter("led_mode").as_string();
        detection_confidence_threshold_ = get_parameter("detection_confidence_threshold").as_double();
    }

    void setupCamera(CameraInstance& camera, const std::string& name, const std::string& mxid)
    {
        camera.name = name;
        camera.mxid = mxid;

        camera.device = createDevice(name, mxid);
        camera.pipeline = std::make_shared<dai::Pipeline>(camera.device);

        auto cam = camera.pipeline->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        const float kNnFps = 6.0f;
        dai::NNArchive nn_archive(model_path_);
        auto detNet = camera.pipeline->create<dai::node::DetectionNetwork>();
        detNet->build(cam, nn_archive, kNnFps);

        camera.qRgb = detNet->passthrough.createOutputQueue(1, false);
        camera.qDet = detNet->out.createOutputQueue(1, false);
        //camera.qDepth = stereo->depth.createOutputQueue(1, false);


        camera.pipeline->start();
        setupRosInterfaces(name);
        setupConverters(name);

        RCLCPP_INFO(
            get_logger(),
            "[%s] Pipeline started. Topics: /%s/image, /%s/detections, /%s/detection_string",
            name.c_str(),
            name.c_str(),
            name.c_str(),
            name.c_str());
    }

    std::shared_ptr<dai::Device> createDevice(const std::string& name, const std::string& mxid)
    {
        if (mxid.empty()) {
            RCLCPP_WARN(get_logger(), "[%s] MXID not specified, using first available device.", name.c_str());
            return std::make_shared<dai::Device>();
        }

        dai::DeviceInfo info(mxid);
        return std::make_shared<dai::Device>(info);
    }

    void setupRosInterfaces(const std::string& name)
    {
        const std::string ns = "/" + name;
        pub_image_[name] = create_publisher<sensor_msgs::msg::Image>(ns + "/image", 10);
        pub_det_[name] = create_publisher<vision_msgs::msg::Detection2DArray>(ns + "/detections", 10);
        pub_det_string_[name] = create_publisher<std_msgs::msg::String>(ns + "/detection_string", 10);
        //pub_depth_[name]      = create_publisher<sensor_msgs::msg::Image>(ns + "/depth", 10);
    }

    void setupConverters(const std::string& name)
    {
        converters_img_[name] = std::make_unique<depthai_bridge::ImageConverter>(name + "_frame", true);
        converters_det_[name] = std::make_unique<depthai_bridge::ImgDetectionConverter>(name + "_frame", true);
        //converters_depth_[name] = std::make_unique<depthai_bridge::ImageConverter>(name + "_frame", true);
    }

    void startTimer()
    {
        timer_ = create_wall_timer(
            std::chrono::milliseconds(timer_period_ms_),
            [this]() { loop(); });
    }

    void loop()
    {
        for (auto& camera : cameras_) {
            processCamera(camera);
        }
    }

    void processCamera(CameraInstance& camera)
    {
        publishLatestImage(camera);
        publishLatestDetections(camera);
    }

    void publishLatestImage(CameraInstance& camera)
    {
        const std::string& n = camera.name;

        if (!camera.qRgb) {
            return;
        }

        std::shared_ptr<dai::ImgFrame> inRgb;
        std::shared_ptr<dai::ImgFrame> tmp;
        while ((tmp = camera.qRgb->tryGet<dai::ImgFrame>())) {
            inRgb = tmp;
        }

        if (!inRgb || pub_image_[n]->get_subscription_count() == 0) {
            return;
        }

        std::deque<sensor_msgs::msg::Image> msgs;
        converters_img_[n]->toRosMsg(inRgb, msgs);
        if (!msgs.empty()) {
            auto& msg = msgs.front();
            msg.header.stamp = now();
            msg.header.frame_id = n + "_frame";
            pub_image_[n]->publish(msg);
        }
    }

    void publishLatestDetections(CameraInstance& camera)
    {
        const std::string& n = camera.name;

        std::shared_ptr<dai::ImgDetections> inDet;
        std::shared_ptr<dai::ImgDetections> tmpDet;
        while ((tmpDet = camera.qDet->tryGet<dai::ImgDetections>())) {
            inDet = tmpDet;
        }

        if (!inDet) {
            return;
        }

        const auto latency = std::chrono::steady_clock::now() - inDet->getTimestamp();
        const double latency_ms = std::chrono::duration<double, std::milli>(latency).count();
        RCLCPP_INFO(
            get_logger(),
            "[%s] latency end-to-end: %.1f ms (seq %ld) | %zu det",
            n.c_str(),
            latency_ms,
            inDet->getSequenceNum(),
            inDet->detections.size());

        std::deque<vision_msgs::msg::Detection2DArray> msgs;
        converters_det_[n]->toRosMsg(inDet, msgs);
        if (msgs.empty()) {
            return;
        }

        auto& msg = msgs.front();
        msg.header.stamp = now();
        msg.header.frame_id = n + "_frame";

        if (!msg.detections.empty() && !msg.detections[0].results.empty()) {
            auto& det = msg.detections[0];
            const double pixels = det.bbox.size_x * det.bbox.size_y;
            const auto class_id = det.results[0].hypothesis.class_id;
            const double score = det.results[0].hypothesis.score;

            if (pixels > bbox_area_threshold_) {
                RCLCPP_INFO(
                    get_logger(),
                    "[%s] Detected: %s (%.2f)",
                    n.c_str(),
                    class_id.c_str(),
                    score);
                RCLCPP_INFO(get_logger(), "[%s] Detection area: %.0f pixels", n.c_str(), pixels);
            }

                std_msgs::msg::String det_str;
                det_str.data = class_id + " (" + std::to_string(score) + ")";
                pub_det_string_[n]->publish(det_str);

                // Trigger LED matrix display only when detection confidence exceeds threshold
                if (score >= detection_confidence_threshold_) {
                    // By default we display the detection class string coming from the model.
                    // If you'd like to map numeric class ids to board-specific color names,
                    // uncomment and edit the example mapping below and set `color` accordingly.
                    // Example mapping (leave commented until your board supports color codes):
                    // std::string color;
                    // if (class_id == "0" || class_id == "BEE") color = "green"; // class 0 -> green
                    // else if (class_id == "1" || class_id == "BUTTERFLY") color = "yellow"; // class 1 -> yellow
                    // else if (class_id == "2" || class_id == "LADYBUG") color = "red"; // class 2 -> red
                    // else color = class_id; // fallback: display raw class string

                    std::string color = class_id; // current behavior: display class label
                    triggerLed(color);
                }
        }

        pub_det_[n]->publish(msg);
    }

    // --- LED helper methods ---
    void triggerLed(const std::string& color) {
        if (!led_matrix_enabled_) return;
        RCLCPP_INFO(get_logger(), "[LED] mode=%s color=%s", led_mode_.c_str(), color.c_str());
        std::thread t([this, color]() { this->ledSequence(color); });
        t.detach();
    }

    void ledSequence(std::string color) {
        if (!led_matrix_enabled_) return;
        const std::string url = led_matrix_url_;
        try {
            if (led_mode_ == "off") return;

            // text-only sequence: show "<Color> <Side>", wait display_time, then clear with a dot and wait led_wait_time
            std::ostringstream cmd;
            // Show only the detection class/text on the LED matrix. No side/arrow logic.
            cmd << "curl -s -X POST -H \"Content-Type: application/json\" -d '{\"text\":\"" << color << "\"}' " << url << "/text";
            std::system(cmd.str().c_str());
            std::this_thread::sleep_for(std::chrono::duration<double>(led_display_time_));

            std::ostringstream clear_cmd;
            clear_cmd << "curl -s -X POST -H \"Content-Type: application/json\" -d '{\"text\":\".\"}' " << url << "/text";
            std::system(clear_cmd.str().c_str());
            std::this_thread::sleep_for(std::chrono::duration<double>(led_wait_time_));

        } catch (...) {
            RCLCPP_WARN(get_logger(), "LED matrix command failed");
        }
    }

    CameraInstance cameras_[2];
    std::string cam0_mxid_;
    std::string cam1_mxid_;
    std::string model_path_;
    double bbox_area_threshold_;
    int timer_period_ms_;

    // LED matrix settings (defaults are provided via ROS parameters in loadParameters())
    std::string led_matrix_url_;
    bool led_matrix_enabled_;
    double led_display_time_;
    std::string led_mode_;
    double led_wait_time_;
    double detection_confidence_threshold_;

    std::map<std::string, rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr> pub_image_;
    std::map<std::string, rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr> pub_det_;
    std::map<std::string, rclcpp::Publisher<std_msgs::msg::String>::SharedPtr> pub_det_string_;

    std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>> converters_img_;
    std::map<std::string, std::unique_ptr<depthai_bridge::ImgDetectionConverter>> converters_det_;

    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char* argv[])
{
    signal(SIGINT, [](int) { rclcpp::shutdown(); });
    signal(SIGTERM, [](int) { rclcpp::shutdown(); });

    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<YoloDetectorFinalNode>());
    rclcpp::shutdown();
    return 0;
}
