#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/string.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <deque>
#include <string>

class YoloRosNode : public rclcpp::Node {
public:
    YoloRosNode() : Node("yolo_detector"),
        img_converter_("camera_frame", true),
        det_converter_("camera_frame", true)
    {
        loadParameters();
        setupRosInterfaces();
        setupPipeline();
        connectCamera();

        timer_ = create_wall_timer(
            std::chrono::milliseconds(timer_period_ms_),
            std::bind(&YoloRosNode::loop, this)
        );

        RCLCPP_INFO(get_logger(), "YOLO detector ready. Model: '%s'", model_path_.c_str());
    }

private:
    // ── Parameters ────────────────────────────────────────────────────────────

    void loadParameters()
    {
        declare_parameter<std::string>("model_path",        "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        declare_parameter<std::string>("camera_frame",      "camera_frame");
        declare_parameter<std::string>("image_topic",       "/yolo/image");
        declare_parameter<std::string>("detections_topic",  "/yolo/detections");
        declare_parameter<std::string>("final_class_topic", "/yolo/final_class");
        declare_parameter<int>        ("timer_period_ms",   33);

        model_path_        = get_parameter("model_path").as_string();
        camera_frame_      = get_parameter("camera_frame").as_string();
        image_topic_       = get_parameter("image_topic").as_string();
        detections_topic_  = get_parameter("detections_topic").as_string();
        final_class_topic_ = get_parameter("final_class_topic").as_string();
        timer_period_ms_   = static_cast<int>(get_parameter("timer_period_ms").as_int());
    }

    // ── ROS interfaces ────────────────────────────────────────────────────────

    void setupRosInterfaces()
    {
        pub_image_ = create_publisher<sensor_msgs::msg::Image>(image_topic_, 10);
        pub_det_   = create_publisher<vision_msgs::msg::Detection2DArray>(detections_topic_, 10);
        pub_class_ = create_publisher<std_msgs::msg::String>(final_class_topic_, 10);
    }

    // ── DepthAI pipeline ──────────────────────────────────────────────────────

    void setupPipeline()
    {
        device_   = std::make_shared<dai::Device>();
        pipeline_ = std::make_shared<dai::Pipeline>(device_);

        auto cam = pipeline_->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        dai::NNArchive nn_archive(model_path_);

        auto detection_network = pipeline_->create<dai::node::DetectionNetwork>();
        detection_network->build(cam, nn_archive);

        qRgb_ = detection_network->passthrough.createOutputQueue();
        qDet_ = detection_network->out.createOutputQueue();

        RCLCPP_INFO(get_logger(), "DepthAI pipeline configured.");
    }

    void connectCamera()
    {
        pipeline_->start();
        RCLCPP_INFO(get_logger(), "DepthAI pipeline started.");
    }

    // ── Main loop ─────────────────────────────────────────────────────────────

    void loop()
    {
        auto in_rgb = qRgb_->tryGet<dai::ImgFrame>();
        auto in_det = qDet_->tryGet<dai::ImgDetections>();

        if (in_rgb) {
            publishImage(in_rgb);
        }

        if (in_det) {
            publishDetections(in_det);
        }
    }

    // ── Publishers ────────────────────────────────────────────────────────────

    void publishImage(const std::shared_ptr<dai::ImgFrame>& in_rgb)
    {
        std::deque<sensor_msgs::msg::Image> msgs;
        img_converter_.toRosMsg(in_rgb, msgs);

        if (msgs.empty()) {
            return;
        }

        auto& msg = msgs.front();
        msg.header.stamp    = now();
        msg.header.frame_id = camera_frame_;

        pub_image_->publish(msg);
    }

    void publishDetections(const std::shared_ptr<dai::ImgDetections>& in_det)
    {
        std::deque<vision_msgs::msg::Detection2DArray> msgs;
        det_converter_.toRosMsg(in_det, msgs);

        if (msgs.empty()) {
            return;
        }

        auto& msg = msgs.front();
        msg.header.stamp    = now();
        msg.header.frame_id = camera_frame_;

        if (msg.detections.empty()) {
            RCLCPP_DEBUG(get_logger(), "No detections.");
            pub_det_->publish(msg);
            return;
        }

        for (const auto& detection : msg.detections) {
            handleDetection(detection);
        }

        pub_det_->publish(msg);
    }

    void handleDetection(const vision_msgs::msg::Detection2D& detection)
    {
        if (detection.results.empty()) {
            return;
        }

        const auto& hypothesis = detection.results.front().hypothesis;
        const std::string class_id = hypothesis.class_id;
        const float score = static_cast<float>(hypothesis.score);

        publishFinalClass(class_id, score);
    }

    void publishFinalClass(const std::string& class_id, float confidence)
    {
        RCLCPP_INFO(
            get_logger(),
            "[YOLO] Class='%s' confidence=%.2f",
            class_id.c_str(),
            confidence
        );

        std_msgs::msg::String msg;
        msg.data = class_id;
        pub_class_->publish(msg);
    }

    // ── Utilities ─────────────────────────────────────────────────────────────

    static std::string toLower(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }

    // ── Members ───────────────────────────────────────────────────────────────

    std::shared_ptr<dai::Pipeline>     pipeline_;
    std::shared_ptr<dai::Device>       device_;
    std::shared_ptr<dai::MessageQueue> qRgb_;
    std::shared_ptr<dai::MessageQueue> qDet_;

    depthai_bridge::ImageConverter        img_converter_;
    depthai_bridge::ImgDetectionConverter det_converter_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr            pub_image_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr              pub_class_;
    rclcpp::TimerBase::SharedPtr                                     timer_;

    std::string model_path_;
    std::string camera_frame_;
    std::string image_topic_;
    std::string detections_topic_;
    std::string final_class_topic_;
    int         timer_period_ms_;
};

int main(int argc, char* argv[])
{
    signal(SIGINT,  [](int) { rclcpp::shutdown(); });
    signal(SIGTERM, [](int) { rclcpp::shutdown(); });

    rclcpp::init(argc, argv);
    auto node = std::make_shared<YoloRosNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}