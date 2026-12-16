// TangentPMG on tetrahedra for a periodic box, with CG on degree 1: see
// tet_tangent_pmg_periodic_util.h

#include "tet_tangent_pmg_periodic_util.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  test<2>(4, CoarseSolver::cg, "", 17);
  test<3>(4, CoarseSolver::cg, "", 23);
}
