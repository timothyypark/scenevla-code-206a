from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="isaac_ros_bridge",
                executable="isaac_ros_bridge_node",
                name="isaac_ros_bridge",
                output="screen",
                emulate_tty=True,
            )
        ]
    )

