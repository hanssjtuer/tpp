cmake_minimum_required(VERSION 3.16)
project(tpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# PCL io pulls VTK's unused MPI target into its link interface on this machine.
if(NOT TARGET MPI::MPI_C)
  add_library(MPI::MPI_C INTERFACE IMPORTED)
endif()
find_package(PCL 1.14 REQUIRED COMPONENTS common io features search segmentation)

add_library(tpp_dependencies INTERFACE)
target_include_directories(tpp_dependencies INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src ${PCL_INCLUDE_DIRS})
target_link_directories(tpp_dependencies INTERFACE ${PCL_LIBRARY_DIRS})
target_compile_definitions(tpp_dependencies INTERFACE ${PCL_DEFINITIONS})
target_link_libraries(tpp_dependencies INTERFACE ${PCL_LIBRARIES})

foreach(exe region_growing_segmentation band_regions joint_band_fit fold_sections weld_continuity)
  add_executable(${exe} src/${exe}.cpp)
  target_link_libraries(${exe} PRIVATE tpp_dependencies)
endforeach()

include(CTest)
if(BUILD_TESTING)
  foreach(test mesh_bands section_trace sr_fit weld_continuity)
    add_executable(test_${test} tests/test_${test}.cpp)
    target_link_libraries(test_${test} PRIVATE tpp_dependencies)
    add_test(NAME ${test} COMMAND test_${test})
  endforeach()
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME pipeline_labels
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pipeline_labels.py
              $<TARGET_FILE_DIR:region_growing_segmentation>)
  endif()
endif()
