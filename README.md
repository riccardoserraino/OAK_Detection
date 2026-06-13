# Insect Detection ROS 2 Workspace - Luxonis OAK-D PRO


**Authors**: Riccardo Serraino, Giuliano Livi

---

## Project Structure

```text
OAKD_INSECT_DETECTION/
├── .gitignore                       
├── build.sh                         # builds the Docker image
├── start.sh                         # docker compose up (starts container)
├── attach.sh                        # exec into running container
├── stop.sh                          # docker compose down
├── Dockerfile                       # container definition
├── docker-compose.yaml              # service/volume/network config
└── oak_ws/                          # ROS2 workspace root
    └── src/
        └── oak_pkg/                 # single ROS2 package (C++ & Python)
            ├── config/
            │   ├── oak_params.yaml  # ROS2 node parameters 
            │   └── oak_view.rviz    # RViz2 layout for visualising detections
            ├── launch/
            │   ├── yolo_ocr.launch.py  # launches yolo_detector + ocr_service_node + rviz2
            │   └── yolo.launch.py  # launches yolo_detector + rviz2
            ├── models/
            ├── srv/
            │   └── OcrReadService.srv        # custom srv: Image crop -> raw_text + insect_class
            ├── scripts/                      # Python sub-package
            │   ├── __init__.py               # marks directory as Python module
            │   └── ocr_service_node.py       # Python ROS2 service: EasyOCR + text classification
            ├── src/
            │   ├── dual_cam_yolo.cpp               # C++ ROS2 node: Double camera + DepthAI pipeline + YOLO  
            │   ├── yolo_detector_final.cpp         # C++ ROS2 node: Double camera + DepthAI pipeline + YOLO 
            │   ├── yolo_detector.cpp               # C++ ROS2 node: DepthAI pipeline + YOLO 
            │   ├── yolo_ocr_dual.cpp               # C++ ROS2 node: Double camera + DepthAI pipeline + YOLO + OCR client
            │   └── yolo_text_reader.cpp            # C++ ROS2 node: DepthAI pipeline + YOLO + OCR client
            ├── CMakeLists.txt                
            └── package.xml                   
```

---

## Usage

Add your user to the docker group:

```bash
sudo usermod -aG docker $USER
```

Make scripts executable:

```bash
chmod +x build.sh start.sh attach.sh stop.sh
```

Then inside the container: 

```bash
chmod +x /oak_ws/src/oak_pkg/oak_pkg/ocr_service_node.py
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

Run classification with YOLO11 only:

```bash
ros2 launch oak_pkg yolo.launch.py
```

Run classification with YOLO11 and read with EasyOCR :

```bash
ros2 launch oak_pkg yolo_ocr.launch.py
```

Run other nodes without rviz debug (e.g. double camera nodes):

```bash
ros2 run oak_pkg <node_name>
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

