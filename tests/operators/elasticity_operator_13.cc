// Portable::ElasticityOperator::interpolate_linear_field() against
// VectorTools::interpolate() of u_d = slope_d (x_d - origin_d) with the
// constrained DoFs set to zero, on a mesh without manifolds whose vertices
// are moved by a smooth map (non-affine cells), with Dirichlet constraints.
// Also: the exceptions for a mesh with a manifold and for hanging nodes.

#include <deal.II/base/function.h>
#include <deal.II/base/tensor_function.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

// subdivided rectangle, vertices moved by a smooth map, refined once;
// refine_left: also the cells with x < 0.4 (hanging nodes)
template <int dim>
void
make_mesh(parallel::distributed::Triangulation<dim> &triangulation, const bool refine_left)
{
  std::vector<unsigned int> repetitions(dim, 3);
  Point<dim>                upper;
  for (unsigned int d = 0; d < dim; ++d)
    upper[d] = 1. + 0.5 * d;
  GridGenerator::subdivided_hyper_rectangle(triangulation, repetitions, Point<dim>(), upper);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> q = p;
      for (unsigned int d = 0; d < dim; ++d)
        q[d] += 0.08 * std::sin(1.3 * p[(d + 1) % dim] + 0.7 * d);
      return q;
    },
    triangulation);
  triangulation.refine_global(1);
  if (refine_left)
    {
      for (const auto &cell : triangulation.active_cell_iterators())
        if (cell->is_locally_owned() && cell->center()[0] < 0.4)
          cell->set_refine_flag();
      triangulation.execute_coarsening_and_refinement();
    }
}



template <int dim, int fe_degree>
void
test()
{
  using Number     = double;
  using VectorType = DeviceVectorType<Number>;
  using Material   = Portable::SaintVenantKirchhoffMaterial<dim, Number>;
  using Operator   = Portable::ElasticityOperator<dim, fe_degree, Number, Material>;

  constexpr double tolerance = 1e-12;

  deallog << "dim = " << dim << ", fe_degree = " << fe_degree << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  make_mesh(triangulation, false);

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

  const Operator op(dof_handler, constraints, Material{1.7, 0.6}, false);

  Point<dim>     origin;
  Tensor<1, dim> slope;
  for (unsigned int d = 0; d < dim; ++d)
    {
      origin[d] = -0.3 + 0.2 * d;
      slope[d]  = 0.7 - 0.4 * d;
    }

  VectorType field, reference;
  op.initialize_dof_vector(field);
  op.initialize_dof_vector(reference);
  op.interpolate_linear_field(field, origin, slope);

  {
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(locally_owned_dofs,
                                                                       locally_relevant_dofs,
                                                                       MPI_COMM_WORLD);
    VectorTools::interpolate(mapping,
                             dof_handler,
                             VectorFunctionFromTensorFunctionObject<dim, Number>(
                               [&](const Point<dim> &x)
                               {
                                 Tensor<1, dim, Number> value;
                                 for (unsigned int d = 0; d < dim; ++d)
                                   value[d] = slope[d] * (x[d] - origin[d]);
                                 return value;
                               }),
                             host);
    constraints.set_zero(host);
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    rw.import_elements(host, VectorOperation::insert);
    reference.import_elements(rw, VectorOperation::insert);
  }

  deallog << "n_dofs = " << dof_handler.n_dofs() << std::endl;
  report("interpolate_linear_field", relative_l2_difference(field, reference), tolerance);
}



// whether interpolate_linear_field() throws on a mesh with a manifold
// (hyper_ball) or with hanging nodes
void
test_exceptions()
{
  constexpr int dim = 2;
  using Material    = Portable::SaintVenantKirchhoffMaterial<dim, double>;
  using Operator    = Portable::ElasticityOperator<dim, 1, double, Material>;

  for (const std::string mesh : {"manifold", "hanging nodes"})
    {
      parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
      if (mesh == "manifold")
        {
          GridGenerator::hyper_ball(triangulation);
          triangulation.refine_global(1);
        }
      else
        make_mesh(triangulation, true);

      const FESystem<dim> fe(FE_Q<dim>{1}, dim);
      DoFHandler<dim>     dof_handler(triangulation);
      dof_handler.distribute_dofs(fe);
      AffineConstraints<double> constraints;
      constraints.reinit(dof_handler.locally_owned_dofs(),
                         DoFTools::extract_locally_relevant_dofs(dof_handler));
      DoFTools::make_hanging_node_constraints(dof_handler, constraints);
      constraints.close();

      const Operator           op(dof_handler, constraints, Material{1.7, 0.6}, false);
      DeviceVectorType<double> field;
      op.initialize_dof_vector(field);
      bool thrown = false;
      try
        {
          op.interpolate_linear_field(field, Point<dim>(), Tensor<1, dim>({1., 1.}));
        }
      catch (const ExceptionBase &)
        {
          thrown = true;
        }
      deallog << "mesh with " << mesh << ": exception " << (thrown ? "thrown" : "NOT thrown")
              << std::endl;
    }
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
  test_exceptions();
}
