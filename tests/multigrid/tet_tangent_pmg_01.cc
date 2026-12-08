// TangentPMG on tetrahedra, CG with the inverse diagonal on degree 1: see
// tet_tangent_pmg_util.h

#include "tet_tangent_pmg_util.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  const MaterialSvk   svk{1.7, 0.6};
  const MaterialOgden ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  // 15, 17, 29 and 49 iterations
  test<2>("svk", svk, 20);
  test<3>("svk", svk, 22);
  test<2>("ogden folded", ogden, 36);
  test<3>("ogden folded", ogden, 60);
}
