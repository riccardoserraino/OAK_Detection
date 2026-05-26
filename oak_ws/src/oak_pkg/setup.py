from setuptools import setup

package_name = "oak_pkg"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="you",
    maintainer_email="riccard.serraino@gmail.com",
    description="OAK-D YOLO + OCR ROS2 package",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            # ros2 run oak_pkg ocr_service_node
            "ocr_service_node = oak_pkg.ocr_service_node:main",
        ],
    },
)