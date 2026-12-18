// Portable::RT::RaviartThomasOperatorBase::vmult_abstracted() with a
// non-constant convective speed w on a sheared (affine) mesh against an
// FEValues/FEInterfaceValues reference of
// factor_mass (u, v) + factor_laplace (grad u, grad v) - (u (x) w, grad v)
// with SIPG face terms and the Lax-Friedrichs flux
// ({u (w.n)} + 1/2 max|w.n| [u], [v]); homogeneous Dirichlet (mirror) on
// x = 0, natural (outflow) boundary conditions elsewhere.
// (0, 0): the convective cell and face terms alone.

#include "../tests.h"

#include "rt_operator_reference.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  const std::vector<std::pair<double, double>> factors = {{0., 0.}, {2.5, 0.7}};
  for (unsigned int degree = 1; degree <= 4; ++degree)
    rt_operator_test::test<2>(degree, true, factors, true);
  for (unsigned int degree = 1; degree <= 3; ++degree)
    rt_operator_test::test<3>(degree, true, factors, true);
}
