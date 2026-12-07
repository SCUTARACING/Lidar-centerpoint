cmake_minimum_required(VERSION 3.8)
project(centerpoint_fsds)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch models docs
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/centerpoint_bridge.py
    scripts/centerpoint_worker.py
    scripts/pillar_worker.py
    scripts/pillar_centerpoint.py
    scripts/pillar_v2.py
    scripts/cone_color_node.py
    scripts/lidar_bev_viz.py
    scripts/fusion_camera_projection.py
    scripts/fusion_bev_viz.py
    scripts/fsds_centerpoint.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  PROGRAMS test/validate_color_sim.py
  DESTINATION share/${PROJECT_NAME}/test
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
