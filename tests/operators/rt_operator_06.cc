// Portable::RT::RaviartThomasOperatorBase::vmult_abstracted() on a
// non-affine mesh (smooth perturbation, then shear; general cells with
// MappingQ(1), grad J != 0 in the cells and at the faces) against an
// FEValues/FEInterfaceValues reference of
// factor_mass (u, v) + factor_laplace (grad u, grad v) - (u (x) w, grad v)
// with SIPG face terms and the Lax-Friedrichs flux
// ({u (w.n)} + 1/2 max|w.n| [u], [v]); homogeneous Dirichlet (mirror) on
// x = 0, natural (outflow) boundary conditions elsewhere.
// (0, 1) without speed: Laplace with SIPG alone; (0, 0) with speed:
// convection with LF flux alone; (2.5, 0.7) with speed: everything.

#include "../tests.h"

#include "rt_operator_reference.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  const std::vector<std::pair<double, double>> laplace    = {{0., 1.}};
  const std::vector<std::pair<double, double>> convection = {{0., 0.}, {2.5, 0.7}};

  for (unsigned int degree = 1; degree <= 4; ++degree)
    {
      rt_operator_test::test<2>(degree, true, laplace, false, true);
      rt_operator_test::test<2>(degree, true, convection, true, true);
    }
  for (unsigned int degree = 1; degree <= 3; ++degree)
    {
      rt_operator_test::test<3>(degree, true, laplace, false, true);
      rt_operator_test::test<3>(degree, true, convection, true, true);
    }
}
