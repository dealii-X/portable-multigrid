// Portable::RT::RaviartThomasOperatorBase::cell_operator_abstracted() with a
// non-constant convective speed w on a sheared (affine) mesh against an
// FEValues reference of
// factor_mass (u, v) + factor_laplace (grad u, grad v) - (u (x) w, grad v).
// (0, 0): the convective cell term alone.

#include "../tests.h"

#include "rt_operator_reference.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  const std::vector<std::pair<double, double>> factors = {{0., 0.}, {2.5, 0.7}};
  for (unsigned int degree = 1; degree <= 4; ++degree)
    rt_operator_test::test<2>(degree, false, factors, true);
  for (unsigned int degree = 1; degree <= 4; ++degree)
    rt_operator_test::test<3>(degree, false, factors, true);
}
