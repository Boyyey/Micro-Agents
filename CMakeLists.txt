cmake_minimum_required(VERSION 3.16)
project(MicroAgents C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(micro_agents STATIC
    src/tiny_transformer.c
    src/micro_agent.c)

target_include_directories(micro_agents PUBLIC include)

add_executable(micro_agents_cli src/main.c)

target_link_libraries(micro_agents_cli PRIVATE micro_agents)
if(NOT WIN32)
    target_link_libraries(micro_agents_cli PRIVATE m)
endif()
