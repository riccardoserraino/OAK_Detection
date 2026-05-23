#!/bin/bash
set -e

# 1. Source ROS 2 core workspace installation binaries
source /opt/ros/humble/setup.bash

# 2. Source the project workspace build path assets if they exist
if [ -f "/oak_ws/install/setup.bash" ]; then
    source /oak_ws/install/setup.bash
fi

# Execute passed arguments or commands if any exist
if [ "$#" -gt 0 ]; then
    exec "$@"
fi

exec "$@"