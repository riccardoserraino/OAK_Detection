#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"
#include <cstdlib>
#include <csignal>
#include <string>
#include <thread>

// The first thing to do is to understand the mxid of the cameras:
// python3 -c "import depthai as dai; [print(d.getMxId()) for d in dai.Device.getAllAvailableDevices()]"


// ─────────────────────────────────────────────────────────
// Struttura dati per una singola camera + pipeline
// ─────────────────────────────────────────────────────────
struct CameraInstance {
    std::string name;       // "cam0", "cam1"
    std::string mxid;

    std::shared_ptr<dai::Device>       device;
    std::shared_ptr<dai::Pipeline>     pipeline;
    std::shared_ptr<dai::MessageQueue> qRgb;
    std::shared_ptr<dai::MessageQueue> qDet;
    std::shared_ptr<dai::MessageQueue> qDepth;
};

// ─────────────────────────────────────────────────────────
// Nodo ROS2
// ─────────────────────────────────────────────────────────
class YoloRosNode : public rclcpp::Node {
public:
    YoloRosNode() : Node("yolo_ros_node")
    {
        cam0_mxid_  = "18443010017A3CF500";
        cam1_mxid_  = "18443010118E46F500";
        model_path_ = "ros2_ws/src/task3_pkg/models/best_n11_640x640.tar.xz";

        setupCamera(cam_[0], "cam0", cam0_mxid_);
        setupCamera(cam_[1], "cam1", cam1_mxid_);

        timer_ = create_wall_timer(
            std::chrono::milliseconds(33),
            std::bind(&YoloRosNode::loop, this)
        );

        RCLCPP_INFO(get_logger(), "Both cameras initialized.");
    }

private:

    // float getDepthAtDetection(const dai::ImgDetection& det) {
    //     if (!last_depth_frame_) return -1.0f;

    //     cv::Mat depth_mat = last_depth_frame_->getCvFrame();
    //     if (depth_mat.empty()) return -1.0f;

    //     const int depth_w = depth_mat.cols;
    //     const int depth_h = depth_mat.rows;

    //     // Centro del bounding box in pixel
    //     int cx = static_cast<int>(((det.xmin + det.xmax) / 2.0f) * depth_w);
    //     int cy = static_cast<int>(((det.ymin + det.ymax) / 2.0f) * depth_h);

    //     // Regione 40x40 attorno al centro
    //     int half = 20;
    //     int x1 = std::clamp(cx - half, 0, depth_w - 1);
    //     int y1 = std::clamp(cy - half, 0, depth_h - 1);
    //     int x2 = std::clamp(cx + half, 0, depth_w - 1);
    //     int y2 = std::clamp(cy + half, 0, depth_h - 1);

    //     if (x2 <= x1 || y2 <= y1) return -1.0f;

    //     cv::Mat roi = depth_mat(cv::Rect(x1, y1, x2 - x1, y2 - y1));

    //     // Raccogli solo i valori validi (> 0)
    //     std::vector<uint16_t> valid_values;
    //     for (int r = 0; r < roi.rows; r++) {
    //         for (int c = 0; c < roi.cols; c++) {
    //             uint16_t val = roi.at<uint16_t>(r, c);
    //             if (val > 0) valid_values.push_back(val);
    //         }
    //     }

    //     // Richiedi almeno il 30% di pixel validi nella regione
    //     int total_pixels = roi.rows * roi.cols;
    //     if (valid_values.empty() || (int)valid_values.size() < total_pixels * 0.3) {
    //         return -1.0f;
    //     }

    //     // Calcola la mediana
    //     std::sort(valid_values.begin(), valid_values.end());
    //     return static_cast<float>(valid_values[valid_values.size() / 2]);
    // }

    // sensor_msgs::msg::Image drawBoundingBoxesDAI(const sensor_msgs::msg::Image& ros_image, const std::vector<dai::ImgDetection>& detections){
    //     cv_bridge::CvImagePtr cv_ptr;
    //     cv_ptr = cv_bridge::toCvCopy(ros_image, sensor_msgs::image_encodings::BGR8);

    //     cv::Mat& img = cv_ptr->image;
    //     const int img_w = img.cols;
    //     const int img_h = img.rows;

    //     for (const auto& det : detections) {
    //         int x1 = static_cast<int>(det.xmin * img_w);
    //         int y1 = static_cast<int>(det.ymin * img_h);
    //         int x2 = static_cast<int>(det.xmax * img_w);
    //         int y2 = static_cast<int>(det.ymax * img_h);

    //         cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);

    //         std::string object_detected = "";
    //         if (det.label == 0)      object_detected = "bee";
    //         else if (det.label == 1) object_detected = "butterfly";
    //         else if (det.label == 2) object_detected = "ladybug";
    //         else if (det.label == 3) object_detected = "text";

    //         float depth_mm = getDepthAtDetection(det);
    //         std::string depth_str = (depth_mm > 0)
    //             ? " " + std::to_string(static_cast<int>(depth_mm)) + "mm"
    //             : " --mm";

    //         std::string label = object_detected +
    //                             " " + std::to_string(static_cast<int>(det.confidence * 100)) + "%" +
    //                             depth_str;

    //         int baseline = 0;
    //         cv::Size text_size = cv::getTextSize(
    //             label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);

    //         cv::Point text_tl(x1, y1 - text_size.height - 4);
    //         cv::Point text_br(x1 + text_size.width, y1);

    //         if (text_tl.y < 0) {
    //             text_tl.y = y1 + text_size.height + 4;
    //             text_br.y = y1 + text_size.height * 2 + 4;
    //         }

    //         cv::rectangle(img, text_tl, text_br, cv::Scalar(0, 255, 0), cv::FILLED);
    //         cv::putText(img, label,
    //             cv::Point(x1, text_br.y - 2),
    //             cv::FONT_HERSHEY_SIMPLEX, 0.5,
    //             cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    //     }

    //     sensor_msgs::msg::Image output;
    //     cv_ptr->toImageMsg(output);
    //     return output;
    // }
    // ──────────────────────────────────────────────────────
    // Crea pipeline per una singola camera OAK-D Pro
    // ──────────────────────────────────────────────────────
    void setupCamera(CameraInstance& c, const std::string& name, const std::string& mxid)
    {
        c.name = name;
        c.mxid = mxid;

        // Seleziona il device per mxid; se mxid è vuoto prende il prossimo disponibile
        if (mxid.empty()) {
            c.device = std::make_shared<dai::Device>();
            RCLCPP_WARN(get_logger(), "[%s] mxid non specificato, uso il primo device disponibile.", name.c_str());
        } else {
            dai::DeviceInfo info(mxid);
            c.device = std::make_shared<dai::Device>(info);
        }

        c.pipeline = std::make_shared<dai::Pipeline>(c.device);

        // RGB (CAM_A)
        auto cam = c.pipeline->create<dai::node::Camera>();
        cam->build(dai::CameraBoardSocket::CAM_A);

        // Stereo depth (CAM_B + CAM_C)
        auto monoLeft  = c.pipeline->create<dai::node::Camera>();
        auto monoRight = c.pipeline->create<dai::node::Camera>();
        monoLeft->build(dai::CameraBoardSocket::CAM_B);
        monoRight->build(dai::CameraBoardSocket::CAM_C);

        auto stereo = c.pipeline->create<dai::node::StereoDepth>();
        monoLeft->requestFullResolutionOutput()->link(stereo->left);
        monoRight->requestFullResolutionOutput()->link(stereo->right);
        stereo->setDefaultProfilePreset(dai::node::StereoDepth::PresetMode::FAST_ACCURACY);
        stereo->setRectification(true);
        stereo->setLeftRightCheck(true);
        stereo->setExtendedDisparity(false);  // fondamentale per distanze molto piccole
        stereo->setSubpixel(true);          // incompatibile con extendedDisparity

        stereo->initialConfig->setMedianFilter(dai::StereoDepthConfig::MedianFilter::MEDIAN_OFF);
        stereo->initialConfig->postProcessing.decimationFilter.decimationMode = dai::StereoDepthConfig::PostProcessing::DecimationFilter::DecimationMode::PIXEL_SKIPPING;

        stereo->initialConfig->postProcessing.speckleFilter.enable = true;
        stereo->initialConfig->postProcessing.speckleFilter.speckleRange = 12;

        stereo->initialConfig->postProcessing.thresholdFilter.minRange = 600;
        stereo->initialConfig->postProcessing.thresholdFilter.maxRange = 10000;

        // YOLO DetectionNetwork
        dai::NNArchive nnArchive(model_path_);
        auto detNet = c.pipeline->create<dai::node::DetectionNetwork>();
        detNet->build(cam, nnArchive);

        c.qRgb  = detNet->passthrough.createOutputQueue();
        c.qDet  = detNet->out.createOutputQueue();
        c.qDepth = stereo->depth.createOutputQueue();


        // Start the pipeline
        c.pipeline->start();

        // ── Publisher ROS2 con namespace per camera ──────
        const std::string ns = "/" + name;
        pub_image_[name] = create_publisher<sensor_msgs::msg::Image>(ns + "/image", 10);
        pub_det_[name]   = create_publisher<vision_msgs::msg::Detection2DArray>(ns + "/detections", 10);
        pub_depth_[name] = create_publisher<sensor_msgs::msg::Image>(ns + "/depth", 10);

        // ── Converter con frame_id dedicato ──────────────
        converters_img_[name]   = std::make_unique<depthai_bridge::ImageConverter>(name + "_frame", true);
        converters_det_[name]   = std::make_unique<depthai_bridge::ImgDetectionConverter>(name + "_frame", true);
        converters_depth_[name] = std::make_unique<depthai_bridge::ImageConverter>(name + "_frame", true);

        RCLCPP_INFO(get_logger(), "[%s] Pipeline avviata. Topic: %s/image, %s/detections, %s/depth",
                    name.c_str(), ns.c_str(), ns.c_str(), ns.c_str());
    }

    // Principal loop sending messages to ROS2
    void loop()
    {
        for (auto& c : cam_) {
            processCamera(c);
        }
    }

    void processCamera(CameraInstance& c)
    {
        const std::string& n = c.name;

        // RGB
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

        // Detections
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

        // Depth
        if (auto inDepth = c.qDepth->tryGet<dai::ImgFrame>()) {
            std::deque<sensor_msgs::msg::Image> msgs;
            converters_depth_[n]->toRosMsg(inDepth, msgs);
            if (!msgs.empty()) {
                auto& msg = msgs.front();
                msg.header.stamp    = now();
                msg.header.frame_id = n + "_frame";
                pub_depth_[n]->publish(msg);
            }
        }
    }

   

    CameraInstance cam_[2];
    std::string cam0_mxid_, cam1_mxid_, model_path_;

    std::map<std::string, rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr>            pub_image_;
    std::map<std::string, rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr> pub_det_;
    std::map<std::string, rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr>            pub_depth_;

    std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>>        converters_img_;
    std::map<std::string, std::unique_ptr<depthai_bridge::ImgDetectionConverter>> converters_det_;
    std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>>        converters_depth_;

    rclcpp::TimerBase::SharedPtr timer_;
};


// Main loop
int main(int argc, char* argv[]) {
    signal(SIGINT,  [](int){ rclcpp::shutdown(); });
    signal(SIGTERM, [](int){ rclcpp::shutdown(); });

    rclcpp::init(argc, argv);
    auto node = std::make_shared<YoloRosNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}