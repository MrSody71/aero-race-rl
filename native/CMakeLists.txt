cmake_minimum_required(VERSION 3.18)
project(aerorace_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# pybind11 берётся из установленного пакета: pip install pybind11
execute_process(
  COMMAND python -m pybind11 --cmakedir
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")

find_package(pybind11 REQUIRED)

pybind11_add_module(aerorace_native src/physics.cpp)
target_include_directories(aerorace_native PRIVATE include)

# Положить .so туда, где его найдёт Python (рядом с native/build)
set_target_properties(aerorace_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
