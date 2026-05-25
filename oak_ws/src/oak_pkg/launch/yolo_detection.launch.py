import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # Get the package execution directory path
    pkg_dir = get_package_share_directory('yolo_ros_package')
    
    # Specify the path to your saved RViz configuration file
    rviz_config_path = os.path.join(pkg_dir, 'config', 'yolo_view.rviz')

    # Locate the config file from the installed share directory
    config_params = os.path.join(pkg_dir, 'config', 'yolo_params.yaml')

    # Define the YOLO Detector Node execution
    yolo_node = Node(
        package='yolo_ros_package',
        executable='yolo_detector',
        name='yolo_detector',
        parameters=[config_params],
        output='screen'
    )

    # Define the RViz2 Node execution with the config argument (-d)
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path],
        output='screen'
    )

    # Return the description to ROS 2 to launch both together
    return LaunchDescription([
        yolo_node,
        rviz_node
    ])