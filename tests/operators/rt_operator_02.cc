// Portable::RT::RaviartThomasOperatorBase::vmult_abstracted() on a sheared
// (affine) mesh against an FEValues reference of
// factor_mass (u, v) + factor_laplace (grad u, grad v) with SIPG face terms,
// homogeneous Dirichlet on x = 0 and natural boundary conditions elsewhere.

#include "../tests.h"

#include "rt_operator_reference.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  const std::vector<std::pair<double, double>> factors = {{0., 1.}, {2.5, 0.7}};
  for (unsigned int degree = 1; degree <= 4; ++degree)
    rt_operator_test::test<2>(degree, true, factors);
  for (unsigned int degree = 1; degree <= 3; ++degree)
    rt_operator_test::test<3>(degree, true, factors);
}
