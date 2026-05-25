#!/bin/bash

# Variables
CONTAINER_NAME="oak_cameras"

# Run
echo "Spawning Interactive Terminal Session..."
if [ "$(docker ps -q -f name=$CONTAINER_NAME)" ]; then
    echo "Container $CONTAINER_NAME is running. Connecting to it..."
    docker exec -it $CONTAINER_NAME /bin/bash
else
    echo "Container $CONTAINER_NAME is not running."
fi