import glob
from setuptools import setup

package_name = "isaac_ros_bridge"

setup(
    name=package_name,
    version="0.0.1",
    py_modules=["interface_node"],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob.glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="isaac_drone_racer",
    maintainer_email="noreply@example.com",
    description="ROS 2 bridge node for Isaac Drone Racer.",
    license="BSD-3-Clause",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "interface_node = interface_node:main",
            "isaac_ros_bridge_node = interface_node:main",
        ],
    },
)

