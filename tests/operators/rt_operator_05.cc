// Portable::RT::RaviartThomasOperatorBase::cell_operator_abstracted() on a
// non-affine mesh (smooth perturbation, then shear; general cells with
// MappingQ(1), grad J != 0) against an FEValues reference of
// factor_mass (u, v) + factor_laplace (grad u, grad v) - (u (x) w, grad v).
// Cell terms only: the face terms are affine-only so far.

#include "../tests.h"

#include "rt_operator_reference.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  // Laplace alone, mass + Laplace; zero speed
  const std::vector<std::pair<double, double>> laplace = {{0., 1.}, {2.5, 0.7}};
  // convection alone, non-constant speed
  const std::vector<std::pair<double, double>> convection = {{0., 0.}};

  for (unsigned int degree = 1; degree <= 4; ++degree)
    {
      rt_operator_test::test<2>(degree, false, laplace, false, true);
      rt_operator_test::test<2>(degree, false, convection, true, true);
    }
  for (unsigned int degree = 1; degree <= 3; ++degree)
    {
      rt_operator_test::test<3>(degree, false, laplace, false, true);
      rt_operator_test::test<3>(degree, false, convection, true, true);
    }
}
