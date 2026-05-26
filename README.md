# Insect Detection ROS 2 Workspace - Luxonis OAK-D PRO


**Authors**: Riccardo Serraino, Giuliano Livi

---

## Project Structure

```text
OAKD_INSECT_DETECTION/
├── build.sh                         # builds the Docker image
├── start.sh                         # docker compose up (starts container)
├── attach.sh                        # exec into running container
├── stop.sh                          # docker compose down
├── Dockerfile                       # container definition
├── docker-compose.yaml              # service/volume/network config
├── .env                             # environment variables (device paths, ports)
└── oak_ws/                          # ROS2 workspace root
    ├── entrypoint.sh                # sourcing + startup script run inside container
    └── src/
        └── oak_pkg/                 # single ROS2 package (C++ & Python)
            ├── config/
            │   ├── oak_params.yaml  # ROS2 node parameters (model path, topics, timer)
            │   └── oak_view.rviz    # RViz2 layout for visualising detections
            ├── launch/
            │   └── classification.launch.py  # launches yolo_detector + ocr_service_node + rviz2
            ├── models/
            ├── msg/
            │   └── InsectClassification.msg  # custom msg: bbox, confidence, raw_text, insect_class
            ├── srv/
            │   └── OcrReadService.srv        # custom srv: Image crop -> raw_text + insect_class
            ├── oak_pkg/                      # Python sub-package (importable as "import oak_pkg")
            │   ├── __init__.py               # marks directory as Python module
            │   └── ocr_service_node.py       # Python ROS2 service: EasyOCR + text classification
            ├── src/
            │   └── yolo_detector.cpp         # C++ ROS2 node: DepthAI pipeline + OCR client
            ├── CMakeLists.txt                # build rules: C++ exe, Python install, rosidl generation
            ├── package.xml                   # ROS2 package manifest and dependencies
            ├── setup.py                      # Python packaging entry point
            └── setup.cfg                     # Python install paths config
```

---

## Usage

Add your user to the docker group:

```bash
sudo usermod -aG docker $USER
```

Make scripts executable:

```bash
chmod +x build.sh start.sh attach.sh stop.sh oak_ws/entrypoint.sh
chmod +x /oak_ws/src/oak_pkg/oak_pkg/ocr_service_node.py # Python service 
```


### 1. Build Environment

Build the Docker image and compile DepthAI dependencies:

```bash
./build.sh
```

### 2. Start Container

Start ROS 2 container with GUI support:

```bash
./start.sh
```

### 3. Attach to Container

Open a shell inside the container:

```bash
./attach.sh
```

Then remove old build, install, log for a safer build: 

```bash
rm -rf build install log
```

### 4. Build ROS 2 Workspace

Run inside the container workspace:

```bash
colcon build --symlink-install
source install/setup.bash
```

### 5. Run ROS 2 Nodes

Example:

```bash
ros2 launch oak_pkg classification.launch.py
```

Open additional terminals with:

```bash
./attach.sh
```

### 6. Stop Environment

Exit container:

```bash
exit
```

Stop all services:

```bash
./stop.sh
```

