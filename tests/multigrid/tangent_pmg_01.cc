// TangentPMG on hexahedra with MueLu on degree 1 for a periodic box: u = H X + w
// with w periodic in all directions and one corner (so all of them) prescribed,
// not zero. The element matrices of the level operator on the device (cells)
// and FEValues on the host assemble the matrix of MueLu. w is not periodic at
// the slaves, which nothing may read. CG with one V-cycle as the
// preconditioner: the solution is checked with the tangent of an FEValues loop
// between AffineConstraints::distribute() and condense(), the iterations
// against a bound. H is set after the setup (set_macroscopic_gradient()).

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <string>

#include "../tests.h"

#include "../../source/newton_elasticity/tangent_pmg.h"
#include "../operators/deformed_mesh_util.h"

using namespace dealii;
using namespace deformed_mesh_test;

constexpr int dim = 3;

using VectorType = DeviceVectorType<double>;
using Material   = Portable::
  AffineGradientMaterial<dim, double, Portable::SaintVenantKirchhoffMaterial<dim, double>>;

VectorType
to_device(const Vector<double> &host, const IndexSet &owned, VectorType vec)
{
  LinearAlgebra::ReadWriteVector<double> rw(owned);
  for (const auto i : owned)
    rw(i) = host[i];
  vec.import_elements(rw, VectorOperation::insert);
  return vec;
}



// the owned ones of all ranks
IndexSet
collect_prescribed(const IndexSet &prescribed, const IndexSet &owned)
{
  IndexSet result(owned.size());
  for (const auto &indices :
       Utilities::MPI::all_gather(MPI_COMM_WORLD, (prescribed & owned).get_index_vector()))
    for (const auto i : indices)
      result.add_index(i);
  return result;
}



template <int degree>
void
test(const unsigned int n_subdivisions,
     const std::string &assembly,
     const unsigned int max_iterations)
{
  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  // refined from 2 or 3 cells per direction: p4est in debug mode checks the
  // whole coarse mesh for every periodic face
  const unsigned int n_refinements = (n_subdivisions >= 12) ? 2 : (n_subdivisions >= 4) ? 1 : 0;
  GridGenerator::subdivided_hyper_cube(
    triangulation, n_subdivisions >> n_refinements, 0., 1., true);
  deformed_mesh_test::add_periodicity(triangulation);
  triangulation.refine_global(n_refinements);
  // of period 1, so that opposite faces stay periodic
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> result = p;
      for (unsigned int d = 0; d < dim; ++d)
        result[d] += 0.04 * std::sin(2. * numbers::PI * p[(d + 1) % dim] + d);
      return result;
    },
    triangulation);

  const FESystem<dim> fe(FE_Q<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  const auto level_setup = [](const DoFHandler<dim>     &level_dof_handler,
                              AffineConstraints<double> &level_constraints,
                              IndexSet                  &prescribed)
  {
    level_constraints.reinit(level_dof_handler.locally_owned_dofs(),
                             DoFTools::extract_locally_relevant_dofs(level_dof_handler));
    for (unsigned int d = 0; d < dim; ++d)
      DoFTools::make_periodicity_constraints(
        level_dof_handler, 2 * d, 2 * d + 1, d, level_constraints);
    level_constraints.close();

    // the corner without a constraint: the master of the others
    prescribed = IndexSet(level_dof_handler.n_dofs());
    for (const auto &cell : level_dof_handler.active_cell_iterators())
      for (const unsigned int v : cell->vertex_indices())
        {
          if (cell->is_artificial())
            continue;
          bool corner = true;
          for (unsigned int d = 0; d < dim; ++d)
            {
              bool on_boundary = false;
              for (unsigned int side = 0; side < 2; ++side)
                if (cell->face(2 * d + side)->at_boundary())
                  for (const unsigned int w : cell->face(2 * d + side)->vertex_indices())
                    on_boundary = on_boundary || cell->face(2 * d + side)->vertex_index(w) ==
                                                   cell->vertex_index(v);
              corner = corner && on_boundary;
            }
          if (corner)
            for (unsigned int c = 0; c < dim; ++c)
              if (!level_constraints.is_constrained(cell->vertex_dof_index(v, c)))
                prescribed.add_index(cell->vertex_dof_index(v, c));
        }
  };

  AffineConstraints<double> constraints;
  IndexSet                  prescribed;
  level_setup(dof_handler, constraints, prescribed);
  const IndexSet owned          = dof_handler.locally_owned_dofs();
  const IndexSet all_prescribed = collect_prescribed(prescribed, owned);
  AssertDimension(all_prescribed.n_elements(), dim);
  const AffineConstraints<double> all_constraints =
    deformed_mesh_test::gather_constraints(constraints, owned);

  Tensor<2, dim> H;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      H[i][j] = (i == j) ? 0.1 / (1. + i) : 0.02 * (1. + i - 2. * j);
  const Material material(Portable::SaintVenantKirchhoffMaterial<dim, double>{1.7, 0.6},
                          Tensor<2, dim>());

  using FineLevel = Portable::ElasticityTangentLevelOperator<dim, degree, double, Material>;
  FineLevel                         fine_level(dof_handler, constraints, material, prescribed);
  TangentPMG<dim, double, Material> pmg(fine_level,
                                        constraints,
                                        prescribed,
                                        material,
                                        material,
                                        level_setup,
                                        3,
                                        1e-6,
                                        CoarseSolver::amg_vcycle);
  pmg.set_coarse_assembly(assembly);
  fine_level.set_macroscopic_gradient(H);
  pmg.set_macroscopic_gradient(H);

  Vector<double> w(dof_handler.n_dofs()), b(dof_handler.n_dofs());
  for (unsigned int i = 0; i < w.size(); ++i)
    {
      // large at the slaves: the tangent is useless if anything reads them
      w[i] = (all_constraints.is_constrained(i) ? 3. : 0.01 / n_subdivisions) * std::sin(1.3 * i);
      b[i] = (all_constraints.is_constrained(i) || all_prescribed.is_element(i)) ?
               0. :
               std::cos(0.7 * i);
    }
  VectorType w_device, x_device, residual_device;
  fine_level.initialize_dof_vector(w_device);
  x_device                  = w_device;
  residual_device           = w_device;
  const VectorType b_device = to_device(b, owned, w_device);
  w_device                  = to_device(w, owned, w_device);

  fine_level.linearize(residual_device, w_device);
  pmg.update(w_device);

  deallog << "degrees";
  for (unsigned int l = pmg.n_levels(); l-- > 0;)
    deallog << " " << pmg.degree(l);
  deallog << ", " << assembly << ", cells = " << triangulation.n_global_active_cells()
          << ", dofs = " << dof_handler.n_dofs() << std::endl;

  ReductionControl     control(200, 0., 1e-10);
  SolverCG<VectorType> cg(control);
  cg.solve(fine_level, x_device, b_device, pmg);
  if (control.last_step() <= max_iterations)
    deallog << "iterations OK" << std::endl;
  else
    deallog << "iterations " << control.last_step() << " > " << max_iterations << std::endl;

  LinearAlgebra::ReadWriteVector<double> rw(owned);
  rw.import_elements(x_device, VectorOperation::insert);
  Vector<double> x(dof_handler.n_dofs());
  for (const auto i : owned)
    x[i] = rw(i);
  Utilities::MPI::sum(x, MPI_COMM_WORLD, x);
  // the values of the masters at the slaves
  all_constraints.distribute(x);
  all_constraints.distribute(w);

  const MappingQ<dim> mapping(degree);
  const QGauss<dim>   quadrature(degree + 1);
  FEValues<dim>       fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector     displacement(0);
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  std::vector<Tensor<2, dim>>          grad_w(quadrature.size()), grad_x(quadrature.size());
  Vector<double>                       a_x(dof_handler.n_dofs());
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (!cell->is_locally_owned())
        continue;
      fe_values.reinit(cell);
      cell->get_dof_indices(indices);
      fe_values[displacement].get_function_gradients(w, grad_w);
      fe_values[displacement].get_function_gradients(x, grad_x);
      for (unsigned int q = 0; q < quadrature.size(); ++q)
        {
          const Tensor<2, dim> I  = unit_symmetric_tensor<dim>();
          const Tensor<2, dim> F  = I + H + grad_w[q];
          const Tensor<2, dim> G  = grad_x[q];
          const Tensor<2, dim> E  = 0.5 * (transpose(F) * F - I);
          const Tensor<2, dim> dE = 0.5 * (transpose(F) * G + transpose(G) * F);
          const Tensor<2, dim> dP =
            G * (1.7 * trace(E) * I + 1.2 * E) + F * (1.7 * trace(dE) * I + 1.2 * dE);
          for (unsigned int i = 0; i < indices.size(); ++i)
            a_x[indices[i]] +=
              scalar_product(dP, fe_values[displacement].gradient(i, q)) * fe_values.JxW(q);
        }
    }
  Utilities::MPI::sum(a_x, MPI_COMM_WORLD, a_x);
  all_constraints.condense(a_x);
  all_constraints.set_zero(a_x);
  for (const auto i : all_prescribed)
    a_x[i] = 0.;

  a_x -= b;
  const double error = a_x.l2_norm() / b.l2_norm();
  if (error < 1e-8)
    deallog << "solution OK" << std::endl;
  else
    deallog << "solution: relative residual " << error << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  MPILogInitAll                    log;

  // 1, 12, 16, 15 (host 14) and 15 iterations; MueLu is a direct solver with
  // the 375 DoFs on degree 1 of 64 cells
  for (const std::string assembly : {"cells", "host"})
    {
      test<1>(4, assembly, 2);
      test<2>(4, assembly, 14);
      test<4>(2, assembly, 18);
      test<1>(12, assembly, 17);
      test<2>(12, assembly, 17);
    }
}
