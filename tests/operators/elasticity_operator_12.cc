// Portable::ElasticityOperator::integrate_stress() with the Saint
// Venant-Kirchhoff material on the curved, sheared mesh of
// deformed_mesh_util.h: the integrals of P (row-major), of 1 and of det(F)
// against a CPU FEValues reference with P = F S in closed form. u is nonzero
// on the constrained DoFs, which the operator reads as zero.

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <int dim, int fe_degree, int n_q_points_1d = fe_degree + 1>
void
test()
{
  using Number     = double;
  using VectorType = DeviceVectorType<Number>;
  using Material   = Portable::SaintVenantKirchhoffMaterial<dim, Number>;
  using Operator   = Portable::ElasticityOperator<dim, fe_degree, Number, Material, n_q_points_1d>;

  constexpr double tolerance = 1e-12;

  const Material material{1.7, 0.6};

  deallog << "dim = " << dim << ", fe_degree = " << fe_degree
          << ", n_q_points_1d = " << n_q_points_1d << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  const CurvedShearedManifold<dim>          manifold;
  make_deformed_triangulation(triangulation, manifold, dim == 2 ? 3 : 2);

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

  const Operator op(dof_handler, constraints, material, false);

  VectorType u;
  op.initialize_dof_vector(u);
  fill_source(u, locally_owned_dofs);
  u *= 0.05;

  const auto sums = op.integrate_stress(u);

  // reference
  LinearAlgebra::distributed::Vector<double, MemorySpace::Host> u_host(locally_owned_dofs,
                                                                       locally_relevant_dofs,
                                                                       MPI_COMM_WORLD);
  {
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    rw.import_elements(u, VectorOperation::insert);
    for (const auto i : locally_owned_dofs)
      u_host(i) = constraints.is_constrained(i) ? 0. : rw(i);
  }
  u_host.update_ghost_values();

  const QGauss<dim> quadrature(n_q_points_1d);
  FEValues<dim>     fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector displacement(0);
  std::vector<Tensor<2, dim>>      grad_u(quadrature.size());
  std::vector<double>              reference(dim * dim + 2, 0.);
  const Tensor<2, dim>             identity = unit_symmetric_tensor<dim>();
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u_host, grad_u);
        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            const Tensor<2, dim> F = identity + grad_u[q];
            const Tensor<2, dim> E = 0.5 * (transpose(F) * F - identity);
            const Tensor<2, dim> S = material.lambda * trace(E) * identity + 2. * material.mu * E;
            const Tensor<2, dim> P = F * S;
            for (unsigned int d = 0; d < dim; ++d)
              for (unsigned int e = 0; e < dim; ++e)
                reference[d * dim + e] += P[d][e] * fe_values.JxW(q);
            reference[dim * dim] += fe_values.JxW(q);
            reference[dim * dim + 1] += determinant(F) * fe_values.JxW(q);
          }
      }
  Utilities::MPI::sum(reference, MPI_COMM_WORLD, reference);

  deallog << "n_dofs = " << dof_handler.n_dofs() << std::endl;

  double norm_p = 0., error_p = 0.;
  for (unsigned int k = 0; k < dim * dim; ++k)
    {
      norm_p += reference[k] * reference[k];
      error_p += (sums[k] - reference[k]) * (sums[k] - reference[k]);
    }
  report("integral of P", std::sqrt(error_p / norm_p), tolerance);
  report("volume",
         std::abs(sums[dim * dim] - reference[dim * dim]) / reference[dim * dim],
         tolerance);
  report("integral of det(F)",
         std::abs(sums[dim * dim + 1] - reference[dim * dim + 1]) / reference[dim * dim + 1],
         tolerance);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1>();
  test<2, 2>();
  test<2, 3>();
  test<3, 1>();
  test<3, 2>();
  test<3, 3>();
  // fe_degree + 2 points
  test<3, 2, 4>();
  // general kernel: too many points for the transformation to collocation
  test<3, 1, 3>();
}
