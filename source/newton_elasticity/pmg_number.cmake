# Number type of the p-multigrid levels of the Newton driver: double, or
# float (levels in float, the outer solver in double; MueLu: amg_number.cmake)
set(NEWTON_ELASTICITY_PMG_NUMBER "double" CACHE STRING
  "number type of the p-multigrid levels: double or float")
function(newton_elasticity_pmg_number _target)
  if(NOT NEWTON_ELASTICITY_PMG_NUMBER MATCHES "^(double|float)$")
    message(FATAL_ERROR "NEWTON_ELASTICITY_PMG_NUMBER must be double or float, "
      "not ${NEWTON_ELASTICITY_PMG_NUMBER}")
  endif()
  target_compile_definitions(${_target} PRIVATE
    NEWTON_ELASTICITY_PMG_NUMBER=${NEWTON_ELASTICITY_PMG_NUMBER})
endfunction()
