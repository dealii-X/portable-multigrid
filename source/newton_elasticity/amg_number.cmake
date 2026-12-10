# Number type of the MueLu matrix and hierarchy of the Newton driver: double,
# or float (needs a Trilinos with Tpetra instantiated for float)
set(NEWTON_ELASTICITY_AMG_NUMBER "double" CACHE STRING
  "number type of the MueLu AMG of the Newton driver: double or float")
function(newton_elasticity_amg_number _target)
  if(NOT NEWTON_ELASTICITY_AMG_NUMBER MATCHES "^(double|float)$")
    message(FATAL_ERROR "NEWTON_ELASTICITY_AMG_NUMBER must be double or float, "
      "not ${NEWTON_ELASTICITY_AMG_NUMBER}")
  endif()
  target_compile_definitions(${_target} PRIVATE
    NEWTON_ELASTICITY_AMG_NUMBER=${NEWTON_ELASTICITY_AMG_NUMBER})
endfunction()
