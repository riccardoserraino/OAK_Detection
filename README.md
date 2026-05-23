# Insect Detection ROS 2 Workspace


**Authors**: Riccardo Serraino, Giuliano Livi

---

## Project Structure

```text
OAKD_INSECT_DETECTION/
├── build.sh
├── start.sh
├── attach.sh
├── stop.sh
├── Dockerfile
├── docker-compose.yaml
├── .env
└── oak_ws/
    ├── entrypoint.sh
    └── src/
        └── oak_pkg/
            ├── src
            ├── srv
            ├── config
            ├── models
            ├── launch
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
chmod +x build.sh start.sh attach.sh stop.sh oak_ws/entrypoint.sh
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

### 4. Build ROS 2 Workspace

Run inside the container:

```bash
colcon build --symlink-install
source install/setup.bash
```

After the first --symlink-install build is done, the next builds can be done simply with:

```bash
colcon build
source install/setup.bash
```

### 5. Run ROS 2 Nodes

Example:

```bash
ros2 launch yolo_ros_package yolo_detection.launch.py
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

