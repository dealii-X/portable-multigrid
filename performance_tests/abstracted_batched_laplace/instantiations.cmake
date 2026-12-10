# Which degrees program.cc instantiates, e.g.
#   -DABSTRACTED_BATCHED_LAPLACE_DEGREES="2;3"
# (every degree is a set of nvcc kernels of its own)
set(ABSTRACTED_BATCHED_LAPLACE_DEGREES "1;2;3;4;5;6;7;8;9" CACHE STRING "degrees to compile: 1 to 9")

# this directory, so that the top-level CMakeLists.txt can call the functions too
set(_abstracted_batched_laplace_dir ${CMAKE_CURRENT_LIST_DIR})

set(_abstracted_batched_laplace_all_degrees 1 2 3 4 5 6 7 8 9)

# One translation unit per degree from instantiation.cc.in, so that their
# kernels compile in parallel instead of serially in program.cc
function(abstracted_batched_laplace_sources _out)
  set(_sources)
  foreach(_degree ${_abstracted_batched_laplace_all_degrees})
    if(NOT _degree IN_LIST ABSTRACTED_BATCHED_LAPLACE_DEGREES)
      continue()
    endif()
    set(_DEGREE ${_degree})
    set(_generated
      ${CMAKE_CURRENT_BINARY_DIR}/abstracted_batched_laplace_instantiations/instantiation_${_degree}.cc)
    configure_file(${_abstracted_batched_laplace_dir}/instantiation.cc.in ${_generated} @ONLY)
    list(APPEND _sources ${_generated})
  endforeach()
  if(NOT _sources)
    message(FATAL_ERROR "No degree selected: "
      "ABSTRACTED_BATCHED_LAPLACE_DEGREES=${ABSTRACTED_BATCHED_LAPLACE_DEGREES}")
  endif()
  set(${_out} ${_sources} PARENT_SCOPE)
endfunction()

# The same selection as macros, for the run-time dispatch of program.cc
function(abstracted_batched_laplace_instantiations _target)
  foreach(_degree ${_abstracted_batched_laplace_all_degrees})
    if(_degree IN_LIST ABSTRACTED_BATCHED_LAPLACE_DEGREES)
      target_compile_definitions(${_target} PRIVATE ABSTRACTED_BATCHED_LAPLACE_DEGREE_${_degree}=1)
    else()
      target_compile_definitions(${_target} PRIVATE ABSTRACTED_BATCHED_LAPLACE_DEGREE_${_degree}=0)
    endif()
  endforeach()
endfunction()
