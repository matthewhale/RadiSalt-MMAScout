cmake_minimum_required(VERSION 3.21)
project(radisalt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(radisalt_core STATIC
    src/inspect.cpp
    src/catalog.cpp
    src/commands.cpp
)

target_include_directories(radisalt_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(radisalt_core PRIVATE /W4 /O2 /EHsc)
    target_compile_definitions(radisalt_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(radisalt_core PRIVATE -Wall -Wextra -O3)
endif()

add_executable(radisalt src/main.cpp)
target_link_libraries(radisalt PRIVATE radisalt_core)

enable_testing()
add_executable(radisalt_tests tests/radisalt_tests.cpp)
target_link_libraries(radisalt_tests PRIVATE radisalt_core)
add_test(NAME radisalt_unit_tests COMMAND radisalt_tests ${CMAKE_CURRENT_SOURCE_DIR})
