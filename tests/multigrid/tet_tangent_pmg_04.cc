// TangentPMG on tetrahedra for a periodic box, with one V-cycle of MueLu on
// degree 1, its matrix assembled from the element matrices on the device
// (cells) or with FEValues on the host: see tet_tangent_pmg_periodic_util.h

#include "tet_tangent_pmg_periodic_util.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  for (const std::string assembly : {"cells", "host"})
    {
      test<1>(4, CoarseSolver::amg_vcycle, assembly, 2);
      test<2>(4, CoarseSolver::amg_vcycle, assembly, 17);
      test<3>(4, CoarseSolver::amg_vcycle, assembly, 18);
      test<1>(8, CoarseSolver::amg_vcycle, assembly, 27);
      test<2>(8, CoarseSolver::amg_vcycle, assembly, 20);
    }
}
