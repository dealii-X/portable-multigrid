// Portable::LaplaceOperatorDG in float, built by reinit() from a double
// operator, with AdditionalData::axis_aligned_cells on a rotated graded box
// with constrained DoFs (as in poisson_cube_bk3_dg), with the face trace
// exchange overlapped with the faces between locally owned cells in vmult().

#include "../tests.h"

#include "laplace_operator_dg_deformed.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test_all<float>(false, false, true, true, true, true);
}
