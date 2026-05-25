#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"
#include <cstdlib>
#include <csignal>
#include <string>

// Note that: for model conversion from pt look at the link: https://hub.luxonis.com/ai/tools?view=page

class YoloRosNode : public rclcpp::Node {

public:
    YoloRosNode() : Node("yolo_detector"),
        img_converter_("camera_frame", true),
        det_converter_("camera_frame", true)
    {
        // Declare and get parameters
        this->declare_parameter<std::string>("model_path", "/oak_ws/src/oak_pkg/models/best_n11_640x640.tar.xz");
        this->declare_parameter<std::string>("camera_frame", "camera_frame");
        this->declare_parameter<std::string>("image_topic", "/yolo/image");
        this->declare_parameter<std::string>("detections_topic", "/yolo/detections");
        this->declare_parameter<int>("timer_period_ms", 33);

        std::string model_path = this->get_parameter("model_path").as_string();        std::string image_topic = this->get_parameter("image_topic").as_string();
        std::string detections_topic = this->get_parameter("detections_topic").as_string();
        int timer_period_ms = this->get_parameter("timer_period_ms").as_int();

        // Setup Publishers
        pub_image_ = this->create_publisher<sensor_msgs::msg::Image>(image_topic, 10);
        pub_det_   = this->create_publisher<vision_msgs::msg::Detection2DArray>(detections_topic, 10);

        // Initialize DepthAI
        setupPipeline(model_path);
        connectCamera();

        // Create main processing loop timer
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(timer_period_ms),
            std::bind(&YoloRosNode::loop, this)
        );
    }

private:
    void setupPipeline(const std::string& model_path) {
        device_ = std::make_shared<dai::Device>();
        pipeline_ = std::make_shared<dai::Pipeline>(device_);

        // CAM_A is the central camera of OAK D Pro
        auto cam = pipeline_->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        // NNArchive loads the .tar.xz file locally with the blob + config.json
        dai::NNArchive nnArchive(model_path);

        auto detectionNetwork = pipeline_->create<dai::node::DetectionNetwork>();
        detectionNetwork->build(cam, nnArchive);

        qRgb_ = detectionNetwork->passthrough.createOutputQueue();
        qDet_ = detectionNetwork->out.createOutputQueue();
    }

    void connectCamera() {
        // After setting up the pipeline, we start the device to begin streaming data
        pipeline_->start();
    }

    void loop() {
        // We check for new frames and detections from the DepthAI device
        auto inRgb = qRgb_->tryGet<dai::ImgFrame>();
        auto inDet = qDet_->tryGet<dai::ImgDetections>();

        // If we received a new image frame, we convert it to a ROS message and publish it
        if (inRgb) {
            std::deque<sensor_msgs::msg::Image> msgs;
            img_converter_.toRosMsg(inRgb, msgs);
            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp = now();
                msg.header.frame_id = "camera_frame";
                pub_image_->publish(msg);
            }
        }

        // If we received new detections, we convert them to a ROS message and publish them
        if (inDet) {
            std::deque<vision_msgs::msg::Detection2DArray> msgs;
            det_converter_.toRosMsg(inDet, msgs);
            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp = now();
                msg.header.frame_id = "camera_frame";
                // Check if we have detections and print the class ID of the first detection
                if (!msg.detections.empty()) {
                    if (!msg.detections[0].results.empty()) {
                        RCLCPP_INFO(get_logger(), "Detected: %s with confidence %.2f", 
                                    msg.detections[0].results[0].hypothesis.class_id.c_str(),
                                    msg.detections[0].results[0].hypothesis.score);        
                    }
                }
                else {
                    RCLCPP_INFO(get_logger(), "No detections");
                }
                pub_det_->publish(msg);
            }
        }
    }

    std::shared_ptr<dai::Pipeline>     pipeline_;
    std::shared_ptr<dai::Device>       device_;
    std::shared_ptr<dai::MessageQueue> qRgb_;
    std::shared_ptr<dai::MessageQueue> qDet_;
    
    depthai_bridge::ImageConverter        img_converter_;
    depthai_bridge::ImgDetectionConverter det_converter_;
    
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr            pub_image_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_det_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char* argv[]) {
    // Handle shutdown signals, ensuring clean shutdown of ROS2 and the DepthAI device
    signal(SIGINT,  [](int){ rclcpp::shutdown(); });
    signal(SIGTERM, [](int){ rclcpp::shutdown(); });
    
    rclcpp::init(argc, argv);
    auto node = std::make_shared<YoloRosNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
