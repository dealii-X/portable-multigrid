// Timing of the elasticity residual (grad v, P(grad u)) on tetrahedra with
// the kernel of kernels/elasticity_benchmark_kernel_tet.h and the materials
// of kernels/portable_local_elasticity_operator.h: FE_SimplexP(degree) on a
// cube of straight tetrahedra, element-local vectors (no gather/scatter),
// u the interpolation of a smooth displacement. One rank. Number type
// ELASTICITY_RESIDUAL_TET_NUMBER (default double; program_float: float;
// program_mixed: double, the linearization data stored in float).
//
//   ./program degree [n_elements (default 2^20)] [n_repetitions (default 10)]
//             [material linear|svk|svk0|ogden|ogden0|ogden2|ogden3|ogden4|ogden5
//              (default svk)]
//             [n_q_points (default: the second of the list)]
//             [geometry affine|points (default affine)]
//             [layout benchmark|packed|element (default benchmark)]
//             [parts all|operator (default all)]
//
//   n_q_points: 1, 6, 14 for degree 1; 6, 14, 35 for degree 2; 14, 35, 59 for
//               degree 3 (QGaussSimplex(1 .. 4), QWitherdenVincentSimplex(5)).
//               The first one is exact for the linear material.
//   geometry:   affine: det J and the inverse Jacobian once per element;
//               points: the 10 values per quadrature point of the benchmark
//   layout:     benchmark: the batches of the benchmark kernel; packed: its
//               batches with a thread per (element, quadrature point) for
//               all threads; element: one thread per element
//
//   parts:      operator: only the operator (no kernel alone, no transfer),
//               for the ladder to the largest size
//
// Timings after one warm-up run. Throughput in element DoFs
// (3 n_shape_functions per element) and in the DoFs of the mesh.
//
//   material:   as performance_tests/elasticity_residual, the name selects
//               what is stored per quadrature point for the linearized
//               operator: linear nothing (it never needs it), svk grad u,
//               ogden grad u, ogden2 .. ogden5 the levels of
//               Portable::OgdenLinearization (eigenvectors, stretches, stress
//               coefficients, folded); svk0, ogden0 nothing, grad u
//               recomputed from u in every application. The kernel alone
//               does not depend on it.
//
// With geometry = affine also Portable::TetElasticityOperator on the same
// mesh, the kernels on the vectors of the DoFHandler with gather/scatter, no
// constrained DoFs: vmult() (operator), evaluate_residual_and_linearize()
// (store), vmult_linearized() at u (linearized) and
// compute_linearized_diagonal() (diagonal); for linear and degree > 1 also
// Portable::TetPolynomialTransfer to degree - 1 (interpolate, prolongate,
// restrict). The materials that store data:
// only with QGaussSimplex(degree + 1), the default of the operator; geometry
// = points: only linear, svk, ogden.
//
// The materials of ELASTICITY_RESIDUAL_TET_MATERIALS and the degrees of
// ELASTICITY_RESIDUAL_TET_DEGREES are compiled (instantiations.cmake).

#include <deal.II/base/mpi.h>

#include <cstdlib>
#include <iostream>
#include <string>

#include "elasticity_residual_tet.h"

using namespace dealii;

bool operator_only = false;

#ifndef ELASTICITY_RESIDUAL_TET_LINEAR
#  define ELASTICITY_RESIDUAL_TET_LINEAR 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_SVK
#  define ELASTICITY_RESIDUAL_TET_SVK 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_SVK0
#  define ELASTICITY_RESIDUAL_TET_SVK0 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_OGDEN
#  define ELASTICITY_RESIDUAL_TET_OGDEN 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_OGDEN0
#  define ELASTICITY_RESIDUAL_TET_OGDEN0 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_OGDEN2
#  define ELASTICITY_RESIDUAL_TET_OGDEN2 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_OGDEN3
#  define ELASTICITY_RESIDUAL_TET_OGDEN3 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_OGDEN4
#  define ELASTICITY_RESIDUAL_TET_OGDEN4 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_OGDEN5
#  define ELASTICITY_RESIDUAL_TET_OGDEN5 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_DEGREE_1
#  define ELASTICITY_RESIDUAL_TET_DEGREE_1 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_DEGREE_2
#  define ELASTICITY_RESIDUAL_TET_DEGREE_2 1
#endif
#ifndef ELASTICITY_RESIDUAL_TET_DEGREE_3
#  define ELASTICITY_RESIDUAL_TET_DEGREE_3 1
#endif



template <typename Material>
int
run_degree(const std::string &material_name,
           const std::string &geometry,
           const std::string &layout,
           const int          degree,
           const unsigned int nq,
           const std::size_t  n_elements,
           const int          n_repetitions)
{
  switch (degree)
    {
#if ELASTICITY_RESIDUAL_TET_DEGREE_1
      case 1:
        return run_instance<1, Material>(
          material_name, geometry, layout, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_DEGREE_2
      case 2:
        return run_instance<2, Material>(
          material_name, geometry, layout, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_DEGREE_3
      case 3:
        return run_instance<3, Material>(
          material_name, geometry, layout, nq, n_elements, n_repetitions);
#endif
      default:
        (void)material_name;
        (void)geometry;
        (void)layout;
        (void)nq;
        (void)n_elements;
        (void)n_repetitions;
        std::cerr << "degree " << degree
                  << " not compiled (ELASTICITY_RESIDUAL_TET_DEGREES, degrees 1 to 3)" << std::endl;
        return 1;
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  AssertThrow(Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1, ExcMessage("one rank only"));

  if (argc < 2)
    {
      std::cerr << "usage: " << argv[0]
                << " degree [n_elements (default 2^20)] [n_repetitions (default 10)]"
                   " [material linear|svk|svk0|ogden|ogden0|ogden2..ogden5 (default svk)]"
                   " [n_q_points]"
                   " [geometry affine|points (default affine)]"
                   " [layout benchmark|packed|element (default benchmark)]"
                   " [parts all|operator (default all)]"
                << std::endl;
      return 1;
    }

  const int          degree        = std::atoi(argv[1]);
  const std::size_t  n_elements    = (argc > 2) ? std::atoll(argv[2]) : (1ull << 20);
  const int          n_repetitions = (argc > 3) ? std::atoi(argv[3]) : 10;
  const std::string  material      = (argc > 4) ? argv[4] : "svk";
  const unsigned int nq            = (argc > 5) ? std::atoi(argv[5]) : 0;
  const std::string  geometry      = (argc > 6) ? argv[6] : "affine";
  const std::string  layout        = (argc > 7) ? argv[7] : "benchmark";
  operator_only                    = (argc > 8) && std::string(argv[8]) == "operator";

#if ELASTICITY_RESIDUAL_TET_LINEAR
  if (material == "linear")
    return run_degree<MaterialLinear>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_SVK
  if (material == "svk")
    return run_degree<MaterialSvk>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_SVK0
  if (material == "svk0")
    return run_degree<MaterialSvk0>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_OGDEN
  if (material == "ogden")
    return run_degree<MaterialOgden>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_OGDEN0
  if (material == "ogden0")
    return run_degree<MaterialOgden0>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_OGDEN2
  if (material == "ogden2")
    return run_degree<MaterialOgden2>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_OGDEN3
  if (material == "ogden3")
    return run_degree<MaterialOgden3>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_OGDEN4
  if (material == "ogden4")
    return run_degree<MaterialOgden4>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
#if ELASTICITY_RESIDUAL_TET_OGDEN5
  if (material == "ogden5")
    return run_degree<MaterialOgden5>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
#endif
  std::cerr << "material " << material
            << " not compiled (ELASTICITY_RESIDUAL_TET_MATERIALS: linear, svk, svk0, ogden, ogden0,"
               " ogden2 .. ogden5)"
            << std::endl;
  return 1;
}
