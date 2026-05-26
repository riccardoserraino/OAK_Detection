import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import TimerAction


def generate_launch_description():

    pkg_dir = get_package_share_directory('oak_pkg')

    # Paths for RViz config and ROS parameters
    rviz_config_path = os.path.join(pkg_dir, 'config', 'oak_view.rviz')
    config_params    = os.path.join(pkg_dir, 'config', 'oak_params.yaml')

    # OCR service (Python)
    # Started first so it is ready before OCR requests arrive
    ocr_node = Node(
        package='oak_pkg',
        executable='ocr_service_node.py',
        name='ocr_service_node',
        output='screen',
    )

    # YOLO + OCR client (C++)
    # Delayed startup to allow EasyOCR model initialization
    yolo_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='oak_pkg',
                executable='yolo_detector',
                name='yolo_detector',
                parameters=[config_params],
                output='screen',
            )
        ]
    )

    # RViz visualization
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path],
        output='screen',
    )

    return LaunchDescription([
        ocr_node,
        yolo_node,
        rviz_node,
    ])