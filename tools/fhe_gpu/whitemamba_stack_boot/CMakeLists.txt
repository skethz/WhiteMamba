cmake_minimum_required(VERSION 3.25.2)
set(CMAKE_CXX_STANDARD 20)
project(whitemamba_stack_boot LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(fideslib REQUIRED CONFIG)
if (fideslib_FOUND)
    message(STATUS "FOUND PACKAGE FIDESlib ${fideslib_VERSION}")
else ()
    message(FATAL_ERROR "PACKAGE FIDESlib NOT FOUND")
endif ()

set(CMAKE_CXX_COMPILER ${FIDESLIB_CXX_COMPILER})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIDESLIB_CXX_FLAGS}")

set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
file(GLOB_RECURSE CXX_SOURCE_FILES ${SOURCE_DIR}/*.cpp ${SOURCE_DIR}/*.hpp)
set_source_files_properties(${CXX_SOURCE_FILES} PROPERTIES LANGUAGE CXX)

add_executable(whitemamba_stack_boot)
target_sources(whitemamba_stack_boot PRIVATE ${CXX_SOURCE_FILES})
target_link_libraries(whitemamba_stack_boot PRIVATE fideslib::fideslib)
