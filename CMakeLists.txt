cmake_minimum_required(VERSION 3.24)
project(extract_depth_groundtruth)

# Find required packages
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED)

# Header-only Sophus library
set(Sophus_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/Sophus)

# Add submodules using modern CMake practices
add_subdirectory(3rdparty/Pangolin)
add_subdirectory(3rdparty/g2o)

# Create your executable
add_executable(${PROJECT_NAME} src/main.cpp src/dataloader/DataLoader.cpp src/triangulation/triangulation.cpp)
add_executable(visualization src/visualization/main.cpp src/visualization/TrajectoryVisualizer.cpp)
add_executable(dense_pointcloud_mapping src/mapping/main.cpp)
add_executable(triangulation src/triangulation/main.cpp src/triangulation/triangulation.cpp)
add_executable(dataloader_test src/dataloader/main.cpp src/dataloader/DataLoader.cpp)

# Use modern CMake target-based configuration
target_include_directories(${PROJECT_NAME} PRIVATE ${Sophus_INCLUDE_DIRS})
target_include_directories(visualization PRIVATE ${Sophus_INCLUDE_DIRS})
target_include_directories(dense_pointcloud_mapping PRIVATE 
    ${Sophus_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
)
target_include_directories(triangulation PRIVATE
        ${Sophus_INCLUDE_DIRS}
        ${PCL_INCLUDE_DIRS}
)

# Use modern CMake targets for proper dependency management
target_link_libraries(${PROJECT_NAME} PRIVATE
        Eigen3::Eigen
        ${OpenCV_LIBS}
        # Pangolin targets
        pango_display
        pango_core
        pango_opengl
        pango_windowing
        pango_plot
        pango_video
        # g2o modern targets (using g2o:: namespace for proper dependency handling)
        g2o::core
        g2o::stuff
        g2o::types_sba
        g2o::types_slam3d
        g2o::solver_dense
        g2o::solver_eigen
)

target_link_libraries(visualization PRIVATE
        Eigen3::Eigen
        ${OpenCV_LIBS}
        # Pangolin targets
        pango_display
        pango_core
        pango_opengl
        pango_windowing
        pango_plot
        pango_video
        # g2o modern targets (using g2o:: namespace for proper dependency handling)
        g2o::core
        g2o::stuff
        g2o::types_sba
        g2o::types_slam3d
        g2o::solver_dense
        g2o::solver_eigen
)

target_link_libraries(dense_pointcloud_mapping PRIVATE
        Eigen3::Eigen
        ${OpenCV_LIBS}
        ${PCL_LIBRARIES}
        # Pangolin targets
        pango_display
        pango_core
        pango_opengl
        pango_windowing
        pango_plot
        pango_video
        # g2o modern targets (using g2o:: namespace for proper dependency handling)
        g2o::core
        g2o::stuff
        g2o::types_sba
        g2o::types_slam3d
        g2o::solver_dense
        g2o::solver_eigen
)

target_link_libraries(triangulation PRIVATE
        Eigen3::Eigen
        ${OpenCV_LIBS}
        ${PCL_LIBRARIES}
        # Pangolin targets
        pango_display
        pango_core
        pango_opengl
        pango_windowing
        pango_plot
        pango_video
        # g2o modern targets (using g2o:: namespace for proper dependency handling)
        g2o::core
        g2o::stuff
        g2o::types_sba
        g2o::types_slam3d
        g2o::solver_dense
        g2o::solver_eigen
)

# DataLoader test executable (minimal dependencies)
target_link_libraries(dataloader_test PRIVATE
        # Only needs standard library - no external dependencies required
)