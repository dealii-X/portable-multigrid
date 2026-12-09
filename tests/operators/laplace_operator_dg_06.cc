// Portable::LaplaceOperatorDG in float, built by reinit() from a double
// operator, on a deformed mesh with constrained DoFs.

#include "../tests.h"

#include "laplace_operator_dg_deformed.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test_all<float>(false, true, false, true, true);
}
