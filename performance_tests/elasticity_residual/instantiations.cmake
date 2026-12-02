# Which materials and degrees program.cc instantiates, e.g.
#   -DELASTICITY_RESIDUAL_MATERIALS=svk -DELASTICITY_RESIDUAL_DEGREES="2;3"
# (every combination is a set of nvcc kernels of its own)
set(ELASTICITY_RESIDUAL_MATERIALS "svk;linear;ogden" CACHE STRING
  "materials to compile: svk, linear, ogden, ogden2 .. ogden5 (the stored levels of OgdenLinearization), svk0, ogden0 (nothing stored), ogdenj (ogden, Jacobi eigensolver)")
set(ELASTICITY_RESIDUAL_DEGREES "1;2;3;4" CACHE STRING "degrees to compile: 1 to 4")

# this directory, so that the top-level CMakeLists.txt can call the functions too
set(_elasticity_residual_dir ${CMAKE_CURRENT_LIST_DIR})

set(_elasticity_residual_all_materials svk linear ogden svk0 ogden0 ogden2 ogden3 ogden4 ogden5 ogdenj)
set(_elasticity_residual_all_degrees 1 2 3 4)

set(_elasticity_residual_type_svk MaterialSvk)
set(_elasticity_residual_type_linear MaterialLinear)
set(_elasticity_residual_type_ogden MaterialOgden)
set(_elasticity_residual_type_svk0 MaterialSvk0)
set(_elasticity_residual_type_ogden0 MaterialOgden0)
set(_elasticity_residual_type_ogden2 MaterialOgden2)
set(_elasticity_residual_type_ogden3 MaterialOgden3)
set(_elasticity_residual_type_ogden4 MaterialOgden4)
set(_elasticity_residual_type_ogden5 MaterialOgden5)
set(_elasticity_residual_type_ogdenj MaterialOgdenJacobi)

# One translation unit per (material, degree) from instantiation.cc.in, so that
# their kernels compile in parallel instead of serially in program.cc
function(elasticity_residual_sources _out)
  set(_sources)
  foreach(_material ${_elasticity_residual_all_materials})
    if(NOT _material IN_LIST ELASTICITY_RESIDUAL_MATERIALS)
      continue()
    endif()
    foreach(_degree ${_elasticity_residual_all_degrees})
      if(NOT _degree IN_LIST ELASTICITY_RESIDUAL_DEGREES)
        continue()
      endif()
      set(_MATERIAL_TYPE ${_elasticity_residual_type_${_material}})
      set(_DEGREE ${_degree})
      set(_generated
        ${CMAKE_CURRENT_BINARY_DIR}/elasticity_residual_instantiations/instantiation_${_material}_${_degree}.cc)
      configure_file(${_elasticity_residual_dir}/instantiation.cc.in ${_generated} @ONLY)
      list(APPEND _sources ${_generated})
    endforeach()
  endforeach()
  if(NOT _sources)
    message(FATAL_ERROR "No (material, degree) combination selected: "
      "ELASTICITY_RESIDUAL_MATERIALS=${ELASTICITY_RESIDUAL_MATERIALS}, "
      "ELASTICITY_RESIDUAL_DEGREES=${ELASTICITY_RESIDUAL_DEGREES}")
  endif()
  set(${_out} ${_sources} PARENT_SCOPE)
endfunction()

# The same selection as macros, for the run-time dispatch of program.cc
function(elasticity_residual_instantiations _target)
  foreach(_material ${_elasticity_residual_all_materials})
    string(TOUPPER ${_material} _upper)
    if(_material IN_LIST ELASTICITY_RESIDUAL_MATERIALS)
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_${_upper}=1)
    else()
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_${_upper}=0)
    endif()
  endforeach()
  foreach(_degree ${_elasticity_residual_all_degrees})
    if(_degree IN_LIST ELASTICITY_RESIDUAL_DEGREES)
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_DEGREE_${_degree}=1)
    else()
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_DEGREE_${_degree}=0)
    endif()
  endforeach()
endfunction()
