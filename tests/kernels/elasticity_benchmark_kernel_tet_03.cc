// The kernels for tetrahedra with other layouts of the threads
// (Benchmark::TetLayout::packed and element), as
// elasticity_benchmark_kernel_tet_02, on 320 elements for several batches.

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
      test<1, 1, true, MaterialLinear, Benchmark::TetLayout::packed>(
        "linear", linear, QGaussSimplex<3>(1), n_teams, 4);
      test<2, 6, true, MaterialLinear, Benchmark::TetLayout::packed>(
        "linear", linear, QGaussSimplex<3>(2), n_teams, 4);
      test<3, 14, true, MaterialLinear, Benchmark::TetLayout::packed>(
        "linear", linear, QGaussSimplex<3>(3), n_teams, 4);
      test<2, 14, true, MaterialSvk, Benchmark::TetLayout::packed>(
        "svk", svk, QGaussSimplex<3>(3), n_teams, 4);
      test<2, 14, true, MaterialOgden, Benchmark::TetLayout::packed>(
        "ogden", ogden, QGaussSimplex<3>(3), n_teams, 4);
      test<3, 35, true, MaterialOgden, Benchmark::TetLayout::packed>(
        "ogden", ogden, QGaussSimplex<3>(4), n_teams, 4);
      test<2, 35, false, MaterialSvk, Benchmark::TetLayout::packed>(
        "svk", svk, QGaussSimplex<3>(4), n_teams, 4);
      test<1, 14, false, MaterialOgden, Benchmark::TetLayout::packed>(
        "ogden", ogden, QGaussSimplex<3>(3), n_teams, 4);
      test<1, 1, true, MaterialLinear, Benchmark::TetLayout::element>(
        "linear", linear, QGaussSimplex<3>(1), n_teams, 4);
      test<2, 6, true, MaterialLinear, Benchmark::TetLayout::element>(
        "linear", linear, QGaussSimplex<3>(2), n_teams, 4);
      test<3, 14, true, MaterialLinear, Benchmark::TetLayout::element>(
        "linear", linear, QGaussSimplex<3>(3), n_teams, 4);
      test<2, 14, true, MaterialSvk, Benchmark::TetLayout::element>(
        "svk", svk, QGaussSimplex<3>(3), n_teams, 4);
      test<2, 14, true, MaterialOgden, Benchmark::TetLayout::element>(
        "ogden", ogden, QGaussSimplex<3>(3), n_teams, 4);
      test<3, 35, true, MaterialOgden, Benchmark::TetLayout::element>(
        "ogden", ogden, QGaussSimplex<3>(4), n_teams, 4);
      test<2, 35, false, MaterialSvk, Benchmark::TetLayout::element>(
        "svk", svk, QGaussSimplex<3>(4), n_teams, 4);
      test<1, 14, false, MaterialOgden, Benchmark::TetLayout::element>(
        "ogden", ogden, QGaussSimplex<3>(3), n_teams, 4);
    }
}
