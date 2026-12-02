// Portable::ElasticityOperator with the linear material, which stores no
// linearization data: evaluate_residual*(), vmult_linearized*() (also before
// any evaluate_residual_and_linearize()) and compute_linearized_diagonal() against the CPU
// FEValues reference of linear elasticity, on the curved, sheared mesh of
// deformed_mesh_util.h.

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <int dim, int fe_degree, int n_q_points_1d = fe_degree + 1>
void
test(const unsigned int n_refinements)
{
  using Number     = double;
  using VectorType = DeviceVectorType<Number>;
  using Material   = Portable::LinearElasticMaterial<dim, Number>;
  using Operator   = Portable::ElasticityOperator<dim, fe_degree, Number, Material, n_q_points_1d>;

  static_assert(Operator::n_linearization_components == 0);

  const Material material{1.7, 0.6};

  deallog << "dim = " << dim << ", fe_degree = " << fe_degree
          << ", n_q_points_1d = " << n_q_points_1d << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  const CurvedShearedManifold<dim>          manifold;
  make_deformed_triangulation(triangulation, manifold, n_refinements);

  const FESystem<dim> fe(FE_Q<dim>{fe_degree}, dim);
  const MappingQ<dim> mapping(fe_degree);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_owned_dofs    = dof_handler.locally_owned_dofs();
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  AffineConstraints<Number> constraints;
  constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
  VectorTools::interpolate_boundary_values(
    mapping, dof_handler, 0, Functions::ZeroFunction<dim, Number>(dim), constraints);
  constraints.close();

  Operator op(dof_handler, constraints, material, false);

  VectorType src, dst, dst_ref, diagonal, diagonal_ref;
  for (VectorType *vec : {&src, &dst, &dst_ref, &diagonal, &diagonal_ref})
    op.initialize_dof_vector(*vec);

  fill_source(src, locally_owned_dofs, &constraints);

  deallog << "n_dofs = " << dof_handler.n_dofs() << std::endl;

  reference_elasticity<dim, Number>(mapping,
                                    dof_handler,
                                    constraints,
                                    n_q_points_1d,
                                    material.lambda,
                                    material.mu,
                                    locally_owned_dofs,
                                    locally_relevant_dofs,
                                    MPI_COMM_WORLD,
                                    src,
                                    dst_ref,
                                    diagonal_ref);

  // nothing to store: valid before any evaluate_residual_and_linearize()
  op.vmult_linearized(dst, src, src);
  report("vmult_linearized before evaluate_residual_and_linearize",
         relative_l2_difference(dst, dst_ref),
         1e-12);
  op.compute_linearized_diagonal(diagonal, src);
  report("compute_linearized_diagonal", relative_l2_difference(diagonal, diagonal_ref), 1e-12);

  op.evaluate_residual(dst, src);
  report("evaluate_residual", relative_l2_difference(dst, dst_ref), 1e-12);
  op.evaluate_residual_fused(dst, src);
  report("evaluate_residual_fused", relative_l2_difference(dst, dst_ref), 1e-12);
  op.evaluate_residual_and_linearize(dst, src);
  report("evaluate_residual_and_linearize", relative_l2_difference(dst, dst_ref), 1e-12);
  op.evaluate_residual_and_linearize_fused(dst, src);
  report("evaluate_residual_and_linearize_fused", relative_l2_difference(dst, dst_ref), 1e-12);
  op.vmult_linearized(dst, src, src);
  report("vmult_linearized", relative_l2_difference(dst, dst_ref), 1e-12);
  op.vmult_linearized_fused(dst, src, src);
  report("vmult_linearized_fused", relative_l2_difference(dst, dst_ref), 1e-12);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1>(2);
  test<2, 2>(2);
  test<3, 1>(1);
  test<3, 2>(1);
  // fe_degree + 2 points
  test<3, 2, 4>(1);
}
