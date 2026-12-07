"""Standalone FSDS CenterPoint + colour + LiDAR BEV + fusion views.

This launch is the LiDAR counterpart of ``2_camera/p7p_slover``'s stack: it
starts the model bridge, the colour perception node, the LiDAR BEV layer and
the two fusion views.  For the combined camera P7P + LiDAR Foxglove window use
``tools/p7p_foxglove/run_p7p_foxglove.sh`` instead -- it includes this stack.
"""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import AndSubstitution, LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = "centerpoint_fsds"
SHARE = get_package_share_directory(PACKAGE)
CONFIG = os.path.join(SHARE, "config")
DEFAULT_CP_PYTHON = os.path.expanduser("~/anaconda3/envs/cp/bin/python")
DEFAULT_CP50_PYTHON = os.path.expanduser("~/venvs/cp50/bin/python")


def generate_launch_description() -> LaunchDescription:
    arguments = [
        DeclareLaunchArgument("model", default_value="pillar_v2f"),
        DeclareLaunchArgument("model_path", default_value=""),
        DeclareLaunchArgument("device", default_value="cuda:0"),
        DeclareLaunchArgument("pillar_device", default_value="cuda:1"),
        DeclareLaunchArgument("score_threshold", default_value="0.25"),
        DeclareLaunchArgument("worker_python", default_value=DEFAULT_CP_PYTHON),
        DeclareLaunchArgument("pillar_python", default_value=DEFAULT_CP50_PYTHON),
        DeclareLaunchArgument("cloud_topic", default_value="/rslidar_points"),
        DeclareLaunchArgument("target_frame", default_value="rear_axle"),
        DeclareLaunchArgument("image_kind", default_value="compressed"),
        DeclareLaunchArgument(
            "image_topic_cam1", default_value="/perception/camera/mv_cam1/compressed"),
        DeclareLaunchArgument(
            "raw_image_topic_cam1", default_value="/perception/camera/mv_cam1"),
        DeclareLaunchArgument(
            "image_topic_cam2", default_value="/perception/camera/mv_cam2/compressed"),
        DeclareLaunchArgument(
            "raw_image_topic_cam2", default_value="/perception/camera/mv_cam2"),
        DeclareLaunchArgument("enable_cam2", default_value="true"),
        DeclareLaunchArgument("enable_fusion", default_value="true"),
        DeclareLaunchArgument("camera_cones_topic", default_value="/p7p/fused/cones"),
        DeclareLaunchArgument("color_mode", default_value="auto"),
    ]

    def node(name, script, params, condition=None):
        return Node(
            package=PACKAGE,
            executable=script,
            name=name,
            output="screen",
            parameters=params,
            condition=condition,
        )

    bridge = node(
        "centerpoint_fsds_bridge",
        "centerpoint_bridge.py",
        [
            os.path.join(CONFIG, "centerpoint_fsds.yaml"),
            {
                "model": LaunchConfiguration("model"),
                "model_path": LaunchConfiguration("model_path"),
                "device": LaunchConfiguration("device"),
                "score_threshold": LaunchConfiguration("score_threshold"),
                "worker_python": LaunchConfiguration("worker_python"),
                "pillar_python": LaunchConfiguration("pillar_python"),
                "pillar_device": LaunchConfiguration("pillar_device"),
                "cloud_topic": LaunchConfiguration("cloud_topic"),
            },
        ],
    )
    color = node(
        "cone_color_node",
        "cone_color_node.py",
        [
            os.path.join(CONFIG, "cone_color.yaml"),
            {"color_mode": LaunchConfiguration("color_mode")},
        ],
    )
    lidar_bev = node(
        "lidar_bev_viz",
        "lidar_bev_viz.py",
        [
            os.path.join(CONFIG, "lidar_visual.yaml"),
            {"target_frame": LaunchConfiguration("target_frame")},
        ],
    )
    projection_cam1 = node(
        "fusion_camera_projection_cam1",
        "fusion_camera_projection.py",
        [
            os.path.join(CONFIG, "fusion_visual.yaml"),
            {
                "camera_role": "right",
                "camera_name": "cam1",
                "image_kind": LaunchConfiguration("image_kind"),
                "image_topic": LaunchConfiguration("image_topic_cam1"),
                "raw_image_topic": LaunchConfiguration("raw_image_topic_cam1"),
                "camera_detections_topic": "/perception/camera/cone_detections_cam1",
                "camera_cones_topic": LaunchConfiguration("camera_cones_topic"),
                "camera_cones_fallback_topic": "/p7p/auto/cones",
                "output_topic": "/fusion_visual/camera_projection/cam1",
                "summary_topic": "/fusion_visual/camera_projection/cam1/summary",
                "camera_config": os.path.join(CONFIG, "camera_config.yaml"),
            },
        ],
        condition=IfCondition(LaunchConfiguration("enable_fusion")),
    )
    projection_cam2 = node(
        "fusion_camera_projection_cam2",
        "fusion_camera_projection.py",
        [
            os.path.join(CONFIG, "fusion_visual.yaml"),
            {
                "camera_role": "left",
                "camera_name": "cam2",
                "image_kind": LaunchConfiguration("image_kind"),
                "image_topic": LaunchConfiguration("image_topic_cam2"),
                "raw_image_topic": LaunchConfiguration("raw_image_topic_cam2"),
                "camera_detections_topic": "/perception/camera/cone_detections_cam2",
                "camera_cones_topic": LaunchConfiguration("camera_cones_topic"),
                "camera_cones_fallback_topic": "/p7p/auto/cones",
                "output_topic": "/fusion_visual/camera_projection/cam2",
                "summary_topic": "/fusion_visual/camera_projection/cam2/summary",
                "camera_config": os.path.join(CONFIG, "camera_config.yaml"),
            },
        ],
        condition=IfCondition(
            AndSubstitution(
                LaunchConfiguration("enable_fusion"),
                LaunchConfiguration("enable_cam2"),
            )
        ),
    )
    fusion_bev = node(
        "fusion_bev_viz",
        "fusion_bev_viz.py",
        [
            os.path.join(CONFIG, "fusion_visual.yaml"),
            {
                "target_frame": LaunchConfiguration("target_frame"),
                "camera_topic": LaunchConfiguration("camera_cones_topic"),
            },
        ],
        condition=IfCondition(LaunchConfiguration("enable_fusion")),
    )

    return LaunchDescription(arguments + [bridge, color, lidar_bev,
                                          projection_cam1, projection_cam2, fusion_bev])
