// Portable::ElasticityOperator with hanging nodes: vmult() and
// compute_diagonal() (there with MatrixFreeTools::compute_diagonal()) against
// the matrix assembled with FEValues and
// AffineConstraints::distribute_local_to_global(), on a mesh of non-affine
// cells with one refined corner and Dirichlet constraints.

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/full_matrix.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <int dim, int fe_degree>
void
test()
{
  using Number     = double;
  using VectorType = DeviceVectorType<Number>;
  using Material   = Portable::LinearElasticMaterial<dim, Number>;

  const Material material{1.7, 0.6};

  deallog << "dim = " << dim << ", fe_degree = " << fe_degree << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(triangulation);
  triangulation.refine_global(dim == 2 ? 2 : 1);
  for (const auto &cell : triangulation.active_cell_iterators())
    if (cell->is_locally_owned() && cell->center().norm() < 0.5 * std::sqrt(double(dim)))
      cell->set_refine_flag();
  triangulation.execute_coarsening_and_refinement();
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> q = p;
      for (unsigned int d = 0; d < dim; ++d)
        q[d] += 0.1 * p[(d + 1) % dim] * p[(d + 1) % dim];
      return q;
    },
    triangulation);

  const FESystem<dim> fe(FE_Q<dim>{fe_degree}, dim);
  const MappingQ<dim> mapping(fe_degree);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_owned_dofs    = dof_handler.locally_owned_dofs();
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  AffineConstraints<Number> constraints(locally_owned_dofs, locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  VectorTools::interpolate_boundary_values(
    mapping, dof_handler, 0, Functions::ZeroFunction<dim, Number>(dim), constraints);
  constraints.close();

  unsigned int n_lines_with_entries = 0;
  for (const auto &line : constraints.get_lines())
    n_lines_with_entries += !line.entries.empty();
  deallog << "hanging nodes: " << std::boolalpha
          << (Utilities::MPI::sum(n_lines_with_entries, MPI_COMM_WORLD) > 0) << std::endl;

  // the condensed matrix, all of it on every rank
  const unsigned int n_dofs = dof_handler.n_dofs();
  FullMatrix<double> matrix(n_dofs, n_dofs);
  {
    const QGauss<dim>  quadrature(fe_degree + 1);
    FEValues<dim>      fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    std::vector<types::global_dof_index> dof_indices(dofs_per_cell);
    std::vector<Tensor<2, dim>>          grads(dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe_values.reinit(cell);
          cell_matrix = 0.;
          for (const unsigned int q : fe_values.quadrature_point_indices())
            {
              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                for (unsigned int c = 0; c < dim; ++c)
                  grads[i][c] = fe_values.shape_grad_component(i, q, c);
              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                for (unsigned int j = 0; j < dofs_per_cell; ++j)
                  cell_matrix(i, j) +=
                    (material.lambda * trace(grads[i]) * trace(grads[j]) +
                     2. * material.mu *
                       scalar_product(symmetrize(grads[i]), symmetrize(grads[j]))) *
                    fe_values.JxW(q);
            }
          cell->get_dof_indices(dof_indices);
          constraints.distribute_local_to_global(cell_matrix, dof_indices, matrix);
        }
    Utilities::MPI::sum(matrix, MPI_COMM_WORLD, matrix);
  }

  Portable::ElasticityOperator<dim, fe_degree, Number, Material> op(dof_handler,
                                                                    constraints,
                                                                    material,
                                                                    false);

  VectorType src, dst, dst_ref, diag_ref;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_ref);
  op.initialize_dof_vector(diag_ref);
  fill_source(src, locally_owned_dofs, &constraints);

  // identity on the constrained DoFs
  {
    Vector<double>                         x(n_dofs), y(n_dofs);
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    rw.import_elements(src, VectorOperation::insert);
    for (const auto i : locally_owned_dofs)
      x(i) = rw(i);
    Utilities::MPI::sum(x, MPI_COMM_WORLD, x);
    matrix.vmult(y, x);
    for (const auto i : locally_owned_dofs)
      rw(i) = constraints.is_constrained(i) ? x(i) : y(i);
    dst_ref.import_elements(rw, VectorOperation::insert);
    for (const auto i : locally_owned_dofs)
      rw(i) = constraints.is_constrained(i) ? 1. : matrix(i, i);
    diag_ref.import_elements(rw, VectorOperation::insert);
  }

  op.vmult(dst, src);
  Kokkos::fence();
  report("vmult", relative_l2_difference(dst, dst_ref), 1e-12);

  op.compute_diagonal();
  Kokkos::fence();
  report("compute_diagonal",
         max_relative_diagonal_error(op.get_matrix_diagonal_inverse()->get_vector(),
                                     diag_ref,
                                     locally_owned_dofs,
                                     MPI_COMM_WORLD),
         1e-12);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1>();
  test<2, 2>();
  test<3, 1>();
  test<3, 2>();
}
