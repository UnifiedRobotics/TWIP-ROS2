cmake_minimum_required(VERSION 3.8)
project(twip_isaacsim_bridge)

find_package(ament_cmake REQUIRED)

# The Isaac Sim script runs from the install share directory under the Isaac Lab python;
# it locates include/, config/ and assets/ relative to its own path.
install(
  DIRECTORY assets config include launch src
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

ament_package()
