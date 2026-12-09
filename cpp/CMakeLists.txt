# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.14)
project(whowhen_cpp LANGUAGES CXX)

# Header-only: include/whowhen.hpp. It loads libwhowhen at run time with dlopen (POSIX only).
add_library(whowhen INTERFACE)
add_library(whowhen::whowhen ALIAS whowhen)
target_include_directories(whowhen INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(whowhen INTERFACE cxx_std_17)
target_link_libraries(whowhen INTERFACE ${CMAKE_DL_LIBS})

option(WHOWHEN_BUILD_TESTS "Build run_cases, which replays tests/cases" ON)
if(WHOWHEN_BUILD_TESTS)
  enable_testing()
  add_executable(run_cases tests/run_cases.cpp)
  target_link_libraries(run_cases PRIVATE whowhen::whowhen ${CMAKE_DL_LIBS})
  # Needs WHOWHEN_LIB and MOJOLEARN_CORE_LIB in the environment.
  add_test(NAME shared_cases
           COMMAND run_cases ${CMAKE_CURRENT_SOURCE_DIR}/../tests/cases)
endif()

include(GNUInstallDirs)
install(FILES include/whowhen.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS whowhen EXPORT whowhenTargets)
install(EXPORT whowhenTargets NAMESPACE whowhen:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/whowhen)
