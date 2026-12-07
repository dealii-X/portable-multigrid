// Portable::LaplaceOperatorDG with AdditionalData::axis_aligned_cells on a graded, rotated box.

#include "../tests.h"

#include "laplace_operator_dg_deformed.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test_all(false, false, true);
}
