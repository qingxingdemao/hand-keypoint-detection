cmake_minimum_required(VERSION 3.0.0)
project(ssne_ai_demo)

include(cmake_config/Paths.cmake)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -O2 -g")
add_compile_options(-Wno-psabi)

include_directories(${M1_SDK_INC_DIR})
include_directories(${M1_SDK_INC_DIR}/smartsoc)

add_executable(ssne_ai_demo 
    ${CMAKE_SOURCE_DIR}/demo_hand.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline_image.cpp
    ${CMAKE_SOURCE_DIR}/src/yolov8_hand.cpp
    ${CMAKE_SOURCE_DIR}/src/osd-device.cpp
    ${CMAKE_SOURCE_DIR}/src/utils.cpp
)

target_include_directories(ssne_ai_demo PRIVATE ${CMAKE_SOURCE_DIR}/include)

target_link_libraries(ssne_ai_demo 
    ${M1_SSNE_LIB} 
    ${M1_CMABUFFER_LIB} 
    ${M1_OSD_LIB} 
    ${M1_SSZLOG_LIB} 
    ${M1_ZLOG_LIB} 
    ${M1_EMB_LIB}
)

install(TARGETS ssne_ai_demo DESTINATION bin)