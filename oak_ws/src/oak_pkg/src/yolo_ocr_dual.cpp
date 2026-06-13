#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/string.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "cv_bridge/cv_bridge.h"
#include "oak_pkg/srv/ocr_read_service.hpp"
#include "depthai/depthai.hpp"
#include "depthai_bridge/ImageConverter.hpp"
#include "depthai_bridge/ImgDetectionConverter.hpp"
#include "image_transport/image_transport.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cctype>
#include <cmath>
#include <deque>
#include <optional>
#include <cstdlib>
#include <string>
#include <thread>


using OcrReadService = oak_pkg::srv::OcrReadService;

struct CameraInstance {
    std::string name;
    std::string mxid;

    std::shared_ptr<dai::Device>       device;
    std::shared_ptr<dai::Pipeline>     pipeline;
    std::shared_ptr<dai::MessageQueue> qRgb;
    std::shared_ptr<dai::MessageQueue> qDet;
    std::shared_ptr<dai::MessageQueue> qDepth;
};

class YoloOcrDualNode : public rclcpp::Node {
    public:
        YoloOcrDualNode()
        : Node("yolo_ocr_dual")
        {   
            loadParameters();
            cam0_mxid_  = "18443010017A3CF500";
            cam1_mxid_  = "18443010118E46F500";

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

        // ========== MAIN CAM LOOP ==========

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
                    pub_image_[n].publish(msg);
                }
            }

            if (auto inDet = c.qDet->tryGet<dai::ImgDetections>()) {
                std::deque<vision_msgs::msg::Detection2DArray> msgs;
                converters_det_[n]->toRosMsg(inDet, msgs);
                if (!msgs.empty()) {
                    auto& msg = msgs.front();
                    msg.header.stamp    = now();
                    msg.header.frame_id = n + "_frame";

                    // Process each detection
                    for (size_t i = 0; i < msg.detections.size(); ++i) {
                        const auto* raw_detection = (i < inDet->detections.size()) ? &inDet->detections[i] : nullptr;
                        handleDetection(msg.detections[i], msg.header, raw_detection);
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

        CameraInstance cam_[2];
        std::string cam0_mxid_, cam1_mxid_, model_path_;


        // Message converters
        std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>>        converters_img_;
        std::map<std::string, std::unique_ptr<depthai_bridge::ImgDetectionConverter>> converters_det_;
        std::map<std::string, std::unique_ptr<depthai_bridge::ImageConverter>>        converters_depth_;

        // ROS publishers and client
        std::map<std::string, image_transport::Publisher> pub_image_;
        std::map<std::string, image_transport::Publisher> pub_depth_;
        std::map<std::string, rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr> pub_det_;

        rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_class_;
        rclcpp::Client<OcrReadService>::SharedPtr ocr_client_;
        rclcpp::CallbackGroup::SharedPtr ocr_callback_group_;

        // Timers
        rclcpp::TimerBase::SharedPtr republish_timer_;

        // Threads
        std::vector<std::thread> threads_;


        // Configuration parameters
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
        auto node = std::make_shared<YoloOcrDualNode>();
        executor.add_node(node);
        executor.spin();
        rclcpp::shutdown();
        return 0;
    }
