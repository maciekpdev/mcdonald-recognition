cmake_minimum_required(VERSION 3.10)

project(mcdonald)

set(OpenCV_DIR C:/Users/macie/opencv/opencv/build)

find_package(OpenCV REQUIRED)

add_executable(mcdonald
  src/main.cpp
  src/invariants/moments/moments.cpp
  src/invariants/extract_invariants.cpp
  src/preprocessing/filters.cpp
  src/selection/selection.cpp
)

target_include_directories(mcdonald PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(mcdonald ${OpenCV_LIBS})
