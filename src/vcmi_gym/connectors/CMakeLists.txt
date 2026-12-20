cmake_minimum_required(VERSION 3.16.0)
project(connector LANGUAGES CXX)

set(CMAKE_MODULE_PATH ${CMAKE_HOME_DIRECTORY}/cmake_modules)

# https://stackoverflow.com/a/69527824
set(Python_VIRTUALENV FIRST)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(VCMI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../vcmi")

# find_package(pybind11 REQUIRED)
add_subdirectory(pybind11)

if(APPLE)
    find_package(Boost REQUIRED COMPONENTS core format)
else()
    find_package(Boost REQUIRED system)
endif()


if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(DEBUG_BUILD 1)
    set(VCMI_BIN_PATH "${VCMI_DIR}/build/bin")
else()
    set(VCMI_BIN_PATH "${VCMI_DIR}/rel/bin")
endif()

find_library(LIBMLCLIENT NAMES mlclient PATHS "${VCMI_BIN_PATH}" NO_DEFAULT_PATH)

if(LIBMLCLIENT)
    message(STATUS "Found libmlclient: ${LIBMLCLIENT}")
else()
    message(FATAL_ERROR "libmlclient not found (searched in \"${VCMI_BIN_PATH}\")")
endif()

include_directories(SYSTEM ${Boost_INCLUDE_DIR})

#
# V15
#
set(CONNECTOR_V15_FILES v15/common.h v15/connector.cpp v15/threadconnector.h v15/threadconnector.cpp)
set(EXPORTER_V15_FILES v15/exporter.h v15/exporter.cpp v15/names.h v15/names.cpp)
pybind11_add_module(connector_v15 ${CONNECTOR_V15_FILES})
pybind11_add_module(exporter_v15 ${EXPORTER_V15_FILES})
target_include_directories(connector_v15 PUBLIC "${VCMI_DIR}")
target_include_directories(connector_v15 PUBLIC "${VCMI_DIR}/AI/MMAI")
target_include_directories(exporter_v15 PUBLIC "${VCMI_DIR}")
target_include_directories(exporter_v15 PUBLIC "${VCMI_DIR}/AI/MMAI")
target_link_libraries(connector_v15 PRIVATE "${Boost_LIBRARIES}")
target_link_libraries(connector_v15 PUBLIC ${LIBMLCLIENT})
set_property(TARGET exporter_v15 PROPERTY SUFFIX)
set_property(TARGET connector_v15 PROPERTY SUFFIX)
if(DEBUG_BUILD)
    target_compile_definitions(connector_v15 PRIVATE DEBUG_BUILD)
    target_compile_definitions(exporter_v15 PRIVATE DEBUG_BUILD)
endif()

#
# V17
#
set(CONNECTOR_V17_FILES v17/common.h v17/connector.cpp v17/threadconnector.h v17/threadconnector.cpp)
set(EXPORTER_V17_FILES v17/exporter.h v17/exporter.cpp v17/names.h v17/names.cpp)
pybind11_add_module(connector_v17 ${CONNECTOR_V17_FILES})
pybind11_add_module(exporter_v17 ${EXPORTER_V17_FILES})
target_include_directories(connector_v17 PUBLIC "${VCMI_DIR}")
target_include_directories(connector_v17 PUBLIC "${VCMI_DIR}/AI/MMAI")
target_include_directories(exporter_v17 PUBLIC "${VCMI_DIR}")
target_include_directories(exporter_v17 PUBLIC "${VCMI_DIR}/AI/MMAI")
target_link_libraries(connector_v17 PRIVATE "${Boost_LIBRARIES}")
target_link_libraries(connector_v17 PUBLIC ${LIBMLCLIENT})
set_property(TARGET exporter_v17 PROPERTY SUFFIX)
set_property(TARGET connector_v17 PROPERTY SUFFIX)
if(DEBUG_BUILD)
    target_compile_definitions(connector_v17 PRIVATE DEBUG_BUILD)
    target_compile_definitions(exporter_v17 PRIVATE DEBUG_BUILD)
endif()

