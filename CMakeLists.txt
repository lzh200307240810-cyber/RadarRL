cmake_minimum_required(VERSION 3.20)
option(CMAKE_EXPORT_COMPILE_COMMANDS "Export compiler flags for C++ editors" ON)
project(SimulationEngine LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Eigen3 3.3 CONFIG QUIET)
if(NOT TARGET Eigen3::Eigen)
    find_path(EIGEN3_INCLUDE_DIR Eigen/Core HINTS ENV EIGEN3_INCLUDE_DIR PATH_SUFFIXES eigen3 REQUIRED)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
endif()

find_package(Threads REQUIRED)
add_library(sim_core
    engine/channel/baseband.cpp
    engine/channel/propagation.cpp
    engine/devices/antenna.cpp
    engine/devices/device_system.cpp
    engine/devices/planar_array.cpp
    engine/devices/receiver.cpp
    engine/devices/transmitter.cpp
    engine/signals/waveform.cpp
    engine/entities/entity.cpp
    engine/entities/entity_manager.cpp
    engine/sensors/radar_sensor.cpp
    engine/sensors/pulse_doppler.cpp
    engine/sensors/sensor_system.cpp
    engine/core/event_manager.cpp
    engine/core/scene_loader.cpp
    engine/core/world.cpp
    engine/core/simulation_scheduler.cpp
    engine/recording/simulation_recorder.cpp
    engine/recording/simulation_replay.cpp
    engine/recording/sqlite_writer.cpp
    engine/core/simulation_runner.cpp)
target_compile_features(sim_core PUBLIC cxx_std_20)
target_include_directories(sim_core PUBLIC engine)
target_include_directories(sim_core SYSTEM PRIVATE third_party)
target_link_libraries(sim_core PUBLIC Eigen3::Eigen Threads::Threads)
if(WIN32 AND MSVC)
    set(SIM_SQLITE winsqlite3)
else()
    find_package(SQLite3 REQUIRED)
    set(SIM_SQLITE SQLite::SQLite3)
endif()
target_link_libraries(sim_core PRIVATE ${SIM_SQLITE})

option(SIM_BUILD_PYTHON "Build the synchronous Python interface" OFF)
if(SIM_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    find_path(PYBIND11_INCLUDE_DIR pybind11/pybind11.h
        HINTS "${Python_SITEARCH}/pybind11/include" "${Python_SITEARCH}/torch/include"
        REQUIRED)
    set_target_properties(sim_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
    Python_add_library(sim_engine MODULE WITH_SOABI engine/bindings/python_module.cpp)
    target_include_directories(sim_engine SYSTEM PRIVATE "${PYBIND11_INCLUDE_DIR}")
    target_link_libraries(sim_engine PRIVATE sim_core)
endif()

add_executable(sim_demo examples/sim_demo.cpp)
target_link_libraries(sim_demo PRIVATE sim_core)
target_compile_definitions(sim_demo PRIVATE
    SIM_DEFAULT_SCENE="${CMAKE_CURRENT_SOURCE_DIR}/scenes/multi_target.json")

include(CTest)
if(BUILD_TESTING)
    include(tests/tests.cmake)
endif()
