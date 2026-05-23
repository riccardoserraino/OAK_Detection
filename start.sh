#!/bin/bash
echo "Allowing local X11 UI connections..."
xhost +local:root via > /dev/null 2>&1 || true

echo "Starting OAK-D Container Node Stack..."
docker compose up -d