// Benchmark::LinearElasticityTetKernel
// (kernels/elasticity_benchmark_kernel_tet.h) with the materials of
// kernels/portable_local_elasticity_operator.h and with affine elements:
// the residual (grad v, P(grad u)) against FEValues with
// FE_SimplexP(degree), for the interpolation of a smooth displacement, with
// one geometry per element on straight tetrahedra and one per quadrature
// point on curved ones.

#include "elasticity_benchmark_kernel_tet_common.h"

int
main(int argc, char *argv[])
{
  Kokkos::ScopeGuard kokkos(argc, argv);
  initlog();

  const MaterialLinear linear{1.7, 0.6};
  const MaterialSvk    svk{1.7, 0.6};
  const MaterialOgden  ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  for (const unsigned int n_teams : {1u, 2u})
    {
      // affine elements, the smallest quadrature exact for the linear material
      test<1, 1, true>("linear", linear, QGaussSimplex<3>(1), n_teams);
      test<2, 6, true>("linear", linear, QGaussSimplex<3>(2), n_teams);
      test<3, 14, true>("linear", linear, QGaussSimplex<3>(3), n_teams);
      test<2, 14, true>("svk", svk, QGaussSimplex<3>(3), n_teams);
      test<2, 14, true>("ogden", ogden, QGaussSimplex<3>(3), n_teams);
      test<3, 35, true>("ogden", ogden, QGaussSimplex<3>(4), n_teams);
      // one geometry per quadrature point
      test<2, 35, false>("svk", svk, QGaussSimplex<3>(4), n_teams);
      test<1, 14, false>("ogden", ogden, QGaussSimplex<3>(3), n_teams);
    }
}
