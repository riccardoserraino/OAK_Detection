cmake_minimum_required(VERSION 3.8)
project(oak_pkg)

# Compiler warnings
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

list(APPEND CMAKE_PREFIX_PATH "/opt/ros/humble")

# Dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)

find_package(std_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)

find_package(depthai_v3 REQUIRED CONFIG)
find_package(depthai_bridge_v3 REQUIRED)
find_package(OpenCV REQUIRED)

find_package(image_transport REQUIRED)
find_package(compressed_image_transport REQUIRED)

# Custom ROS interfaces (msg + srv generation)
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/OcrReadService.srv"
  DEPENDENCIES sensor_msgs std_msgs
)

# ---------------- C++ node ----------------
add_executable(yolo_detector src/yolo_detector.cpp)
add_executable(yolo_text_reader src/yolo_text_reader.cpp)
add_executable(yolo_ocr_dual src/yolo_ocr_dual.cpp)
add_executable(yolo_detector_final src/yolo_detector_final.cpp)

ament_target_dependencies(yolo_detector
  rclcpp
  sensor_msgs
  std_msgs
  vision_msgs
  cv_bridge
  depthai_bridge_v3
  depthai_v3
  OpenCV
)

ament_target_dependencies(yolo_text_reader
  rclcpp
  sensor_msgs
  std_msgs
  vision_msgs
  cv_bridge
  depthai_bridge_v3
  depthai_v3
  OpenCV
)

ament_target_dependencies(yolo_ocr_dual
  rclcpp
  sensor_msgs
  std_msgs
  vision_msgs
  cv_bridge
  depthai_bridge_v3
  depthai_v3
  OpenCV
  image_transport
  compressed_image_transport
)

ament_target_dependencies(yolo_detector_final
  rclcpp
  sensor_msgs
  vision_msgs
  std_msgs
  depthai_bridge_v3
  depthai_v3
)




# Link generated ROS interfaces (required in ROS2 Humble+)
rosidl_get_typesupport_target(cpp_typesupport_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp")

target_link_libraries(yolo_detector "${cpp_typesupport_target}")
target_link_libraries(yolo_text_reader "${cpp_typesupport_target}")
target_link_libraries(yolo_ocr_dual "${cpp_typesupport_target}")
target_link_libraries(yolo_detector_final "${cpp_typesupport_target}")


install(TARGETS yolo_detector yolo_text_reader yolo_ocr_dual yolo_detector_final
  DESTINATION lib/${PROJECT_NAME}
)

# ---------------- Python node ----------------
# Install Python executable so it can be run via ros2 run
install(PROGRAMS
  scripts/ocr_service_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# ---------------- Resources ----------------
install(DIRECTORY models/
  DESTINATION share/${PROJECT_NAME}/models
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

# Export ROS dependencies
ament_export_dependencies(rosidl_default_runtime)
ament_package()
