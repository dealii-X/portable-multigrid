cmake_minimum_required(VERSION 3.13.4)

# 1. Set the target name
set(TARGET "program")

# 2. Find deal.II
find_package(deal.II 9.8.0
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
)

if(NOT ${deal.II_FOUND})
  message(FATAL_ERROR "Could not locate deal.II.")
endif()

# 3. Initialize and Project setup
deal_ii_initialize_cached_variables()
project(${TARGET} CXX)

# 4. Source files: the driver plus one generated instantiation per
#    (material, degree), see instantiations.cmake
include(${CMAKE_CURRENT_SOURCE_DIR}/instantiations.cmake)
elasticity_residual_tet_sources(_instantiation_src)
set(TARGET_SRC ${TARGET}.cc ${_instantiation_src})

# 5. Autopilot handles linking, flags (-O3), and Kokkos/MPI setup
deal_ii_invoke_autopilot()

# 6. Include Directories
target_include_directories(${TARGET} PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

# 7. Materials and degrees to compile
elasticity_residual_tet_instantiations(${TARGET})
