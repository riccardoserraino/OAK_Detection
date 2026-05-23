cmake_minimum_required(VERSION 3.8)
project(yolo_ros_package)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

list(APPEND CMAKE_PREFIX_PATH "/opt/ros/humble")

# include all the needed dependencies for the package
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(depthai_v3 REQUIRED CONFIG)
find_package(depthai_bridge_v3 REQUIRED)
find_package(OpenCV REQUIRED)

# here we add the executables
add_executable(yolo_detector src/yolo_detector.cpp)

# here we link the libraries to the executable
ament_target_dependencies(yolo_detector
  rclcpp
  sensor_msgs 
  vision_msgs
  cv_bridge
  depthai_bridge_v3
  depthai_v3
  OpenCV
)

# Installa la cartella dei modelli in modo che ROS 2 possa trovarla a runtime
install(DIRECTORY models/
  DESTINATION share/${PROJECT_NAME}/models
)

# here we install the executable
install(TARGETS yolo_detector
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()