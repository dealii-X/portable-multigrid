// Timing of the nonlinear Saint Venant-Kirchhoff residual R(u) of
// Portable::ElasticityOperator (or, for comparison, the linear operator),
// FESystem(FE_Q(degree), 3) and degree + 1 Gauss points per direction, on one
// mesh per program run (one rank per GPU), all vmult variants:
//   vmult_dealii     deal.II's Portable::FEEvaluation, one cell per team
//   vmult_batched    the batched FEEvaluation of this repository
//   vmult_fused      vmult_batched with the stress inside evaluate_and_apply()
//   vmult_benchmark  the kernel of the dealii-X benchmarks
//   vmult_bk3        the BK3-style counterpart of the benchmark kernel
//   vmult_portable   the portable successor of the benchmark kernel (its own
//                    batch size)
//   (vmult_batched and vmult_fused are evaluate_residual{,_fused}(), which
//   store nothing)
//   residual_linearize       evaluate_residual_and_linearize(): vmult_batched
//                            storing the material's linearization data
//                            (svk, ogden: grad u, 9 doubles per quadrature
//                            point; ogden2 .. ogden5: 15, 18, 25, 27)
//   residual_linearize_fused the same as vmult_fused
//   linearized       the operator linearized at u = src, applied to src: as
//                    vmult_batched, plus the stored data read (svk0, ogden0:
//                    grad u recomputed from u, a second evaluation in a second
//                    set of team memory, nothing stored)
//   linearized_fused the same as vmult_fused
//   diagonal         compute_linearized_diagonal() at u = src
// The linear material stores nothing (its linearized operator is the
// operator itself), so only the vmult_* variants run for it.
// The mesh is a box of 2^k cubes (k = 3 refinements + 0, 1 or 2 directions
// split once more), deformed so that every cell is a general one and all
// variants read the geometry per quadrature point; homogeneous Dirichlet
// conditions on the boundary. Times are the maximum over the ranks, after
// warm-up; |A src - A_dealii src| / |A_dealii src| checks that the variants agree
// (for the linearized variants: against linearized).
// All variants but vmult_dealii (one cell per team) and vmult_portable (its
// own rule) run with the same batch: cells_per_batch, or with 0 the default
// (best warp filling, at most 128 threads per batch). Every line prints the
// batch it ran with.
// With svk, src is scaled by 0.05 (strains of a few percent). With ogden
// (Singh et al. parameters) src is the interpolant of a smooth field
// vanishing on the boundary, |grad u| < 0.2, so that J > 0 everywhere
// (J <= 0 returns NaN early).
// Every line prints the number of non-finite entries of dst (should be 0).
//
//   ./program degree [n_dofs (default 1e7)] [n_repetitions (default 20)]
//             [cells_per_batch (default 0)] [material (default svk)] [mesh.msh] [operator]
//   material: linear, svk, ogden (stores grad u) or ogden2 .. ogden5, the
//   further levels of Portable::OgdenLinearization (eigenvectors, stretches,
//   stress_coefficients, folded), or svk0, ogden0: nothing stored, grad u
//   recomputed (Portable::RecomputedLinearization); ogdenj: ogden with the
//   Jacobi eigensolver
//   mesh.msh: a Gmsh hex mesh in place of the box, not refined (n_dofs
//   ignored), u = 0 on the faces at x_min only (the walls of an alveolar
//   geometry stay free); the field of ogden vanishes on the bounding box;
//   "": the box
//   operator: without vmult_dealii, vmult_benchmark, vmult_bk3 and
//   vmult_portable, which hold a geometry of their own: for the largest size
//   that fits
//
// Only the materials and degrees of the CMake variables
// ELASTICITY_RESIDUAL_MATERIALS and ELASTICITY_RESIDUAL_DEGREES are compiled
// (instantiations.cmake), all of them by default. Each combination is a
// translation unit of its own, so that their kernels compile in parallel;
// run() itself lives in elasticity_residual.templates.h.

#include <deal.II/base/mpi.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "elasticity_residual.h"

using namespace dealii;

#ifndef ELASTICITY_RESIDUAL_SVK
#  define ELASTICITY_RESIDUAL_SVK 1
#endif
#ifndef ELASTICITY_RESIDUAL_LINEAR
#  define ELASTICITY_RESIDUAL_LINEAR 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDEN
#  define ELASTICITY_RESIDUAL_OGDEN 1
#endif
#ifndef ELASTICITY_RESIDUAL_SVK0
#  define ELASTICITY_RESIDUAL_SVK0 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDEN0
#  define ELASTICITY_RESIDUAL_OGDEN0 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDEN2
#  define ELASTICITY_RESIDUAL_OGDEN2 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDEN3
#  define ELASTICITY_RESIDUAL_OGDEN3 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDEN4
#  define ELASTICITY_RESIDUAL_OGDEN4 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDEN5
#  define ELASTICITY_RESIDUAL_OGDEN5 1
#endif
#ifndef ELASTICITY_RESIDUAL_OGDENJ
#  define ELASTICITY_RESIDUAL_OGDENJ 1
#endif
#ifndef ELASTICITY_RESIDUAL_DEGREE_1
#  define ELASTICITY_RESIDUAL_DEGREE_1 1
#endif
#ifndef ELASTICITY_RESIDUAL_DEGREE_2
#  define ELASTICITY_RESIDUAL_DEGREE_2 1
#endif
#ifndef ELASTICITY_RESIDUAL_DEGREE_3
#  define ELASTICITY_RESIDUAL_DEGREE_3 1
#endif
#ifndef ELASTICITY_RESIDUAL_DEGREE_4
#  define ELASTICITY_RESIDUAL_DEGREE_4 1
#endif


template <typename Material>
int
run_degree(const int          degree,
           const double       n_dofs,
           const int          n_repetitions,
           const unsigned int cells_per_batch,
           const std::string &mesh_file,
           const bool         operator_only)
{
  switch (degree)
    {
#if ELASTICITY_RESIDUAL_DEGREE_1
      case 1:
        return run<1, Material>(n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_DEGREE_2
      case 2:
        return run<2, Material>(n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_DEGREE_3
      case 3:
        return run<3, Material>(n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_DEGREE_4
      case 4:
        return run<4, Material>(n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
      default:
        (void)n_dofs;
        (void)n_repetitions;
        (void)cells_per_batch;
        (void)mesh_file;
        (void)operator_only;
        std::cerr << "degree " << degree
                  << " not compiled (ELASTICITY_RESIDUAL_DEGREES, degrees 1 to 4)" << std::endl;
        return 1;
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  if (argc < 2)
    {
      std::cerr << "usage: " << argv[0]
                << " degree [n_dofs (default 1e7)] [n_repetitions (default 20)]"
                << " [cells_per_batch (default 0)]"
                << " [material linear|svk|svk0|ogden|ogden0|ogden2..5|ogdenj (default svk)]"
                << " [mesh.msh or \"\"] [operator]" << std::endl;
      return 1;
    }

  const int          degree          = std::atoi(argv[1]);
  const double       n_dofs          = (argc > 2) ? std::atof(argv[2]) : 1e7;
  const int          n_repetitions   = (argc > 3) ? std::atoi(argv[3]) : 20;
  const unsigned int cells_per_batch = (argc > 4) ? std::atoi(argv[4]) : 0;
  const std::string  material        = (argc > 5) ? argv[5] : "svk";
  const std::string  mesh_file       = (argc > 6) ? argv[6] : "";
  const bool                     operator_only   = (argc > 7) && argv[7] == std::string("operator");
  const std::vector<std::string> materials = {
    "linear", "svk", "svk0", "ogden", "ogden0", "ogden2", "ogden3", "ogden4", "ogden5", "ogdenj"};
  if (std::find(materials.begin(), materials.end(), material) == materials.end())
    {
      std::cerr << "material must be linear, svk, svk0, ogden, ogden0, ogden2 .. ogden5 or ogdenj"
                << std::endl;
      return 1;
    }

#if ELASTICITY_RESIDUAL_LINEAR
  if (material == "linear")
    return run_degree<MaterialLinear>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_SVK
  if (material == "svk")
    return run_degree<MaterialSvk>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDEN
  if (material == "ogden")
    return run_degree<MaterialOgden>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_SVK0
  if (material == "svk0")
    return run_degree<MaterialSvk0>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDEN0
  if (material == "ogden0")
    return run_degree<MaterialOgden0>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDEN2
  if (material == "ogden2")
    return run_degree<MaterialOgden2>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDEN3
  if (material == "ogden3")
    return run_degree<MaterialOgden3>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDEN4
  if (material == "ogden4")
    return run_degree<MaterialOgden4>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDEN5
  if (material == "ogden5")
    return run_degree<MaterialOgden5>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
#if ELASTICITY_RESIDUAL_OGDENJ
  if (material == "ogdenj")
    return run_degree<MaterialOgdenJacobi>(
      degree, n_dofs, n_repetitions, cells_per_batch, mesh_file, operator_only);
#endif
  std::cerr << "material " << material << " not compiled (ELASTICITY_RESIDUAL_MATERIALS)"
            << std::endl;
  return 1;
}
