# Which materials and degrees program.cc (and program_float) instantiate, e.g.
#   -DELASTICITY_RESIDUAL_TET_MATERIALS="linear;svk;ogden5" -DELASTICITY_RESIDUAL_TET_DEGREES=3
set(ELASTICITY_RESIDUAL_TET_MATERIALS "linear;svk;svk0;ogden;ogden0;ogden2;ogden3;ogden4;ogden5"
  CACHE STRING "materials to compile: linear, svk, svk0, ogden, ogden0, ogden2 .. ogden5")
set(ELASTICITY_RESIDUAL_TET_DEGREES "1;2;3" CACHE STRING "degrees to compile: 1 to 3")

set(_elasticity_residual_tet_dir ${CMAKE_CURRENT_LIST_DIR})

set(_elasticity_residual_tet_all_materials linear svk svk0 ogden ogden0 ogden2 ogden3 ogden4 ogden5)
set(_elasticity_residual_tet_all_degrees 1 2 3)

set(_elasticity_residual_tet_type_linear MaterialLinear)
set(_elasticity_residual_tet_type_svk MaterialSvk)
set(_elasticity_residual_tet_type_svk0 MaterialSvk0)
set(_elasticity_residual_tet_type_ogden MaterialOgden)
set(_elasticity_residual_tet_type_ogden0 MaterialOgden0)
set(_elasticity_residual_tet_type_ogden2 MaterialOgden2)
set(_elasticity_residual_tet_type_ogden3 MaterialOgden3)
set(_elasticity_residual_tet_type_ogden4 MaterialOgden4)
set(_elasticity_residual_tet_type_ogden5 MaterialOgden5)

# One translation unit per (material, degree) from instantiation.cc.in, so that
# their kernels compile in parallel; the number type comes from the target
function(elasticity_residual_tet_sources _out)
  set(_sources)
  foreach(_material ${_elasticity_residual_tet_all_materials})
    if(NOT _material IN_LIST ELASTICITY_RESIDUAL_TET_MATERIALS)
      continue()
    endif()
    foreach(_degree ${_elasticity_residual_tet_all_degrees})
      if(NOT _degree IN_LIST ELASTICITY_RESIDUAL_TET_DEGREES)
        continue()
      endif()
      set(_MATERIAL_TYPE ${_elasticity_residual_tet_type_${_material}})
      set(_DEGREE ${_degree})
      set(_generated
        ${CMAKE_CURRENT_BINARY_DIR}/elasticity_residual_tet_instantiations/instantiation_${_material}_${_degree}.cc)
      configure_file(${_elasticity_residual_tet_dir}/instantiation.cc.in ${_generated} @ONLY)
      list(APPEND _sources ${_generated})
    endforeach()
  endforeach()
  if(NOT _sources)
    message(FATAL_ERROR "No (material, degree) combination selected: "
      "ELASTICITY_RESIDUAL_TET_MATERIALS=${ELASTICITY_RESIDUAL_TET_MATERIALS}, "
      "ELASTICITY_RESIDUAL_TET_DEGREES=${ELASTICITY_RESIDUAL_TET_DEGREES}")
  endif()
  set(${_out} ${_sources} PARENT_SCOPE)
endfunction()

# The same selection as macros, for the run-time dispatch of program.cc
function(elasticity_residual_tet_instantiations _target)
  foreach(_material ${_elasticity_residual_tet_all_materials})
    string(TOUPPER ${_material} _upper)
    if(_material IN_LIST ELASTICITY_RESIDUAL_TET_MATERIALS)
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_TET_${_upper}=1)
    else()
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_TET_${_upper}=0)
    endif()
  endforeach()
  foreach(_degree ${_elasticity_residual_tet_all_degrees})
    if(_degree IN_LIST ELASTICITY_RESIDUAL_TET_DEGREES)
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_TET_DEGREE_${_degree}=1)
    else()
      target_compile_definitions(${_target} PRIVATE ELASTICITY_RESIDUAL_TET_DEGREE_${_degree}=0)
    endif()
  endforeach()
endfunction()
