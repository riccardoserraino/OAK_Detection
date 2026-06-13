#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"
#include "image_transport/image_transport.hpp" //new
#include <cstdlib>
#include <csignal>
#include <string>
#include <thread>

struct CameraInstance {
    std::string name;
    std::string mxid;

    std::shared_ptr<dai::Device>       device;
    std::shared_ptr<dai::Pipeline>     pipeline;
    std::shared_ptr<dai::MessageQueue> qRgb;
    std::shared_ptr<dai::MessageQueue> qDet;
    std::shared_ptr<dai::MessageQueue> qDepth;
};

class YoloRosNode : public rclcpp::Node {
public:
    YoloRosNode() : Node("yolo_ros_node")
    {
        cam0_mxid_  = "18443010017A3CF500";
        cam1_mxid_  = "18443010118E46F500";
        model_path_ = "ros2_ws/src/task3_pkg/models/best_n11_640x640.tar.xz";

        setupCamera(cam_[0], "cam0", cam0_mxid_);
        setupCamera(cam_[1], "cam1", cam1_mxid_);

        // ── Avvia un thread dedicato per ogni camera ──
        for (auto& c : cam_) {
            threads_.emplace_back([this, &c]() {
                while (rclcpp::ok()) {
                    processCamera(c);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            });
        }

        RCLCPP_INFO(get_logger(), "Both cameras initialized.");
    }

    // ── Distruttore: aspetta che i thread finiscano ──
    ~YoloRosNode()
    {
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

private:

    void setupCamera(CameraInstance& c, const std::string& name, const std::string& mxid)
    {
        c.name = name;
        c.mxid = mxid;

        if (mxid.empty()) {
            c.device = std::make_shared<dai::Device>();
            RCLCPP_WARN(get_logger(), "[%s] mxid non specificato, uso il primo device disponibile.", name.c_str());
        } else {
            dai::DeviceInfo info(mxid);
            c.device = std::make_shared<dai::Device>(info);
        }

        c.pipeline = std::make_shared<dai::Pipeline>(c.device);

        auto cam = c.pipeline->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);
        
        // SETUP STEREO (opzionale)
        // auto monoLeft  = c.pipeline->create<dai::node::Camera>();
        // auto monoRight = c.pipeline->create<dai::node::Camera>();
        // monoLeft->build(dai::CameraBoardSocket::CAM_B);
        // monoRight->build(dai::CameraBoardSocket::CAM_C);

        // auto stereo = c.pipeline->create<dai::node::StereoDepth>();
        // monoLeft->requestFullResolutionOutput()->link(stereo->left);
        // monoRight->requestFullResolutionOutput()->link(stereo->right);
        // stereo->setDefaultProfilePreset(dai::node::StereoDepth::PresetMode::FAST_ACCURACY);
        // stereo->setRectification(true);
        // stereo->setLeftRightCheck(true);
        // stereo->setExtendedDisparity(false);
        // stereo->setSubpixel(true);

        // stereo->initialConfig->setMedianFilter(dai::StereoDepthConfig::MedianFilter::MEDIAN_OFF);
        // stereo->initialConfig->postProcessing.decimationFilter.decimationMode = dai::StereoDepthConfig::PostProcessing::DecimationFilter::DecimationMode::PIXEL_SKIPPING;
        // stereo->initialConfig->postProcessing.speckleFilter.enable = true;
        // stereo->initialConfig->postProcessing.speckleFilter.speckleRange = 12;
        // stereo->initialConfig->postProcessing.thresholdFilter.minRange = 600;
        // stereo->initialConfig->postProcessing.thresholdFilter.maxRange = 10000;

        dai::NNArchive nnArchive(model_path_);
        auto detNet = c.pipeline->create<dai::node::DetectionNetwork>();
        detNet->build(cam, nnArchive);

        c.qRgb   = detNet->passthrough.createOutputQueue(30, false);
        c.qDet   = detNet->out.createOutputQueue(30, false);
        //c.qDepth = stereo->depth.createOutputQueue(30, false);

        c.pipeline->start();

        const std::string ns = "/" + name;
        pub_image_[name] = image_transport::create_publisher(this, ns + "/image");  //new
        pub_det_[name]   = create_publisher<vision_msgs::msg::Detection2DArray>(ns + "/detections", 10);
        //pub_depth_[name] = image_transport::create_publisher(this, ns + "/depth");   //new

        converters_img_[name]   = std::make_unique<depthai_bridge::ImageConverter>(name + "_frame", true);
        converters_det_[name]   = std::make_unique<depthai_bridge::ImgDetectionConverter>(name + "_frame", true);
        //converters_depth_[name] = std::make_unique<depthai_bridge::ImageConverter>(name + "_frame", true);

        RCLCPP_INFO(get_logger(), "[%s] Pipeline avviata. Topic: %s/image, %s/detections, %s/depth",
                    name.c_str(), ns.c_str(), ns.c_str(), ns.c_str());
    }

    void processCamera(CameraInstance& c)
    {
        const std::string& n = c.name;

        if (auto inRgb = c.qRgb->tryGet<dai::ImgFrame>()) {
            std::deque<sensor_msgs::msg::Image> msgs;
            converters_img_[n]->toRosMsg(inRgb, msgs);
            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp    = now();
                msg.header.frame_id = n + "_frame";
                pub_image_[n]->publish(msg);
            }
        }

        if (auto inDet = c.qDet->tryGet<dai::ImgDetections>()) {
            std::deque<vision_msgs::msg::Detection2DArray> msgs;
            converters_det_[n]->toRosMsg(inDet, msgs);
            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp    = now();
                msg.header.frame_id = n + "_frame";
                if (!msg.detections.empty() && !msg.detections[0].results.empty()) {
                    RCLCPP_INFO(get_logger(), "[%s] Detected: %s (%.2f)",
                                n.c_str(),
                                msg.detections[0].results[0].hypothesis.class_id.c_str(),
                                msg.detections[0].results[0].hypothesis.score);
                }
                pub_det_[n]->publish(msg);
            }
        }

        // if (auto inDepth = c.qDepth->tryGet<dai::ImgFrame>()) {
        //     std::deque<sensor_msgs::msg::Image> msgs;
        //     converters_depth_[n]->toRosMsg(inDepth, msgs);
        //     if (!msgs.empty()) {
        //         auto& msg = msgs.front();
        //         msg.header.stamp    = now();
        //         msg.header.frame_id = n + "_frame";
        //         pub_depth_[n]->publish(msg);
        //     }
        // }
        }

        CameraInstance cam_[2];
        std::string cam0_mxid_, cam1_mxid_, model_path_;

        std::map<std::string, image_transport::Publisher> pub_image_;  //new
        std::map<std::string, image_transport::Publisher> pub_depth_;  //new
        std::map<std::string, rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr> pub_det_;

        std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>>        converters_img_;
        std::map<std::string, std::unique_ptr<depthai_bridge::ImgDetectionConverter>> converters_det_;
        std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>>        converters_depth_;

        // ── timer_ rimosso, sostituito dai thread ──
        std::vector<std::thread> threads_;
    };

    int main(int argc, char* argv[]) {
        signal(SIGINT,  [](int){ rclcpp::shutdown(); });
        signal(SIGTERM, [](int){ rclcpp::shutdown(); });

        rclcpp::init(argc, argv);
        auto node = std::make_shared<YoloRosNode>();
        rclcpp::spin(node);
        rclcpp::shutdown();
        return 0;
    }