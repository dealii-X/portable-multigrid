// Portable::LaplaceOperatorDG on a deformed mesh, with the face trace exchange
// overlapped with the faces between locally owned cells in vmult().

#include "../tests.h"

#include "laplace_operator_dg_deformed.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test_all(false, true, false, false, false, true);
}
