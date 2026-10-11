cmake_minimum_required(VERSION 3.8)
project(twip)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

# Python library (twip.tm151, twip.estimation, twip.policy) used by the real-robot nodes.
ament_python_install_package(${PROJECT_NAME})

# install(PROGRAMS
#   scripts/tm151_node.py
#   scripts/kalman_filter_node.py
#   scripts/twip_policy_node.py
#   DESTINATION lib/${PROJECT_NAME}
# )

install(
  DIRECTORY config urdf launch meshes
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
