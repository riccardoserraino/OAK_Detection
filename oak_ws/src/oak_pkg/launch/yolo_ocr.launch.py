import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import TimerAction


def generate_launch_description():

    pkg_dir = get_package_share_directory('oak_pkg')

    # Shared RViz config and node parameters.
    rviz_config_path = os.path.join(pkg_dir, 'config', 'oak_view.rviz')
    config_params    = os.path.join(pkg_dir, 'config', 'oak_params.yaml')

    ocr_node = Node(
        package='oak_pkg',
        executable='ocr_service_node.py',
        name='ocr_service_node',
        parameters=[config_params],
        output='screen',
    )

    # Launch label may show "-3"; that is only the process index, not the node name.
    text_reader_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='oak_pkg',
                executable='yolo_text_reader',
                name='yolo_text_reader',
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
        text_reader_node,
        rviz_node,
    ])
