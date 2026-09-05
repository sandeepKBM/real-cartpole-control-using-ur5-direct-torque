cmake_minimum_required(VERSION 3.8)
project(real_cartpole_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/RobotStateStamped.msg"
  "msg/ControlOutputStamped.msg"
  "msg/GuardStatus.msg"
  "msg/FlipHoldState.msg"
  "srv/EStop.srv"
  "srv/SetControlMode.srv"
  "srv/ArmMotionOptIn.srv"
  "srv/Home.srv"
  "action/FlipAndHold.action"
  DEPENDENCIES std_msgs builtin_interfaces
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
