import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('oak_pkg')
    rviz_config_path = os.path.join(pkg_dir, 'config', 'oak_view.rviz')
    config_params = os.path.join(pkg_dir, 'config', 'oak_params.yaml')

    # YOLO-only baseline. Use yolo_ocr.launch.py for OCR text reading.
    yolo_node = Node(
        package='oak_pkg',
        executable='yolo_detector',
        name='yolo_detector',
        parameters=[config_params],
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path],
        output='screen',
    )

    return LaunchDescription([yolo_node, rviz_node])
