// TangentPMG on tetrahedra with MueLu on degree 1, as the preconditioner of
// CG and as one V-cycle, and MueLu alone at degree 1: see
// tet_tangent_pmg_util.h. With 320 tetrahedra MueLu is a direct solver (375
// DoFs on degree 1), with 2560 (2187 DoFs) it has two levels.

#include "tet_tangent_pmg_util.h"

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  const MaterialSvk   svk{1.7, 0.6};
  const MaterialOgden ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  for (const CoarseSolver coarse : {CoarseSolver::amg_cg, CoarseSolver::amg_vcycle})
    {
      const bool        cg     = coarse == CoarseSolver::amg_cg;
      const std::string solver = cg ? ", amg cg" : ", amg v-cycle";
      // 1, 15, 17, 29 and 49 iterations; with 2560 tetrahedra 2 and 17 (cg),
      // 16 to 18 (v-cycle)
      test<1>("svk" + solver, svk, 2, coarse);
      test<2>("svk" + solver, svk, 20, coarse);
      test<3>("svk" + solver, svk, 22, coarse);
      test<2>("ogden folded" + solver, ogden, 36, coarse);
      test<3>("ogden folded" + solver, ogden, 60, coarse);
      test<1>("svk" + solver, svk, cg ? 4 : 24, coarse, 8);
      test<2>("svk" + solver, svk, 24, coarse, 8);
    }
}
