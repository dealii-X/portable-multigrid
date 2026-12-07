// TangentPMG on tetrahedra (TetTangentLevels): levels of degree p, ..., 1
// on a parallel::fullydistributed::Triangulation of 320 tetrahedra, the
// tangent at a state u that is not zero on the prescribed DoFs (the face
// x = 1), zero Dirichlet values on the face x = 0. CG with one V-cycle as
// the preconditioner; the solution is checked with the tangent of an
// FEValues loop, D A D + S for the prescribed DoFs, and the number of
// iterations against a bound.

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>

#include <deal.II/numerics/vector_tools.h>

#include <string>

#include "../tests.h"

#include "../../source/newton_elasticity/tangent_pmg_tet.h"

using namespace dealii;

constexpr int dim = 3;

using MaterialSvk   = Portable::SaintVenantKirchhoffMaterial<dim, double>;
using MaterialOgden = Portable::OgdenMaterial<dim,
                                              double,
                                              Portable::EigenSolver::closed_form,
                                              Portable::OgdenLinearization::folded>;

using HostVector   = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;
using DeviceVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Default>;

// |grad u| < 0.2
class Displacement : public Function<dim>
{
public:
  Displacement()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return 0.05 * std::sin(2. * p[(c + 1) % dim] + p[(c + 2) % dim]) +
           0.03 * p[c] * p[(c + 1) % dim];
  }
};



class RightHandSide : public Function<dim>
{
public:
  RightHandSide()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return 0.7 * std::sin(3. * p[c] + p[(c + 1) % dim]) + p[(c + 2) % dim];
  }
};



template <int degree, typename Material>
void
test(const std::string &name, const Material &material, const unsigned int max_iterations)
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  // in blocks of consecutive cells per rank
  Triangulation<dim> serial;
  GridGenerator::subdivided_hyper_cube_with_simplices(serial, 4, 0., 1., true);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> result = p;
      // the faces x = 0 and x = 1 stay in their planes
      result[1] += 0.05 * std::sin(3. * p[2]) * p[0];
      result[2] += 0.05 * std::sin(2. * p[0]) * p[1];
      return result;
    },
    serial);
  const unsigned int n_ranks = Utilities::MPI::n_mpi_processes(comm);
  for (const auto &cell : serial.active_cell_iterators())
    cell->set_subdomain_id(cell->active_cell_index() * n_ranks / serial.n_active_cells());

  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(serial, comm));

  const FESystem<dim> fe(FE_SimplexP<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingFE<dim> mapping(FE_SimplexP<dim>{1});

  // u = 0 on the face x = 0, prescribed on the face x = 1
  const auto level_setup = [&](const DoFHandler<dim>     &level_dof_handler,
                               AffineConstraints<double> &level_constraints,
                               IndexSet                  &prescribed)
  {
    level_constraints.reinit(level_dof_handler.locally_owned_dofs(),
                             DoFTools::extract_locally_relevant_dofs(level_dof_handler));
    VectorTools::interpolate_boundary_values(
      mapping, level_dof_handler, 0, Functions::ZeroFunction<dim>(dim), level_constraints);
    level_constraints.close();

    prescribed = IndexSet(level_dof_handler.n_dofs());
    std::map<types::global_dof_index, double> values;
    VectorTools::interpolate_boundary_values(
      mapping, level_dof_handler, 1, Functions::ZeroFunction<dim>(dim), values);
    for (const auto &[index, value] : values)
      prescribed.add_index(index);
  };

  AffineConstraints<double> constraints;
  IndexSet                  prescribed;
  level_setup(dof_handler, constraints, prescribed);
  const auto is_fixed = [&](const types::global_dof_index index)
  { return constraints.is_constrained(index) || prescribed.is_element(index); };

  using Levels    = TetTangentLevels<double, Material>;
  using FineLevel = typename Levels::template Operator<degree>;
  FineLevel fine_level(dof_handler, constraints, material, prescribed);

  TetTangentPMG<double, Material> pmg(
    fine_level, constraints, prescribed, material, level_setup, 3, 1e-6);

  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  HostVector     u(dof_handler.locally_owned_dofs(), relevant, comm), b(u);
  VectorTools::interpolate(mapping, dof_handler, Displacement(), u);
  constraints.set_zero(u);
  VectorTools::interpolate(mapping, dof_handler, RightHandSide(), b);
  for (const auto index : dof_handler.locally_owned_dofs())
    if (is_fixed(index))
      b(index) = 0.;

  DeviceVector u_device, b_device, x_device, residual_device;
  for (DeviceVector *v : {&u_device, &b_device, &x_device, &residual_device})
    fine_level.initialize_dof_vector(*v);
  HostVector host(u_device.get_partitioner());
  host.copy_locally_owned_data_from(u);
  u_device.import_elements(host, VectorOperation::insert);
  host.copy_locally_owned_data_from(b);
  b_device.import_elements(host, VectorOperation::insert);

  fine_level.linearize(residual_device, u_device);
  pmg.update(u_device);

  deallog << name << ", degrees";
  for (unsigned int l = pmg.n_levels(); l-- > 0;)
    deallog << " " << pmg.degree(l);
  deallog << ", cells = " << tria.n_global_active_cells() << ", dofs = " << dof_handler.n_dofs()
          << std::endl;

  ReductionControl       control(200, 0., 1e-10);
  SolverCG<DeviceVector> cg(control);
  cg.solve(fine_level, x_device, b_device, pmg);
  if (control.last_step() <= max_iterations)
    deallog << "iterations OK" << std::endl;
  else
    deallog << "iterations " << control.last_step() << " > " << max_iterations << std::endl;

  // b - (D A D + S) x with FEValues
  HostVector x(u), x_free(u), reference(u);
  host.import_elements(x_device, VectorOperation::insert);
  x.copy_locally_owned_data_from(host);
  x_free = x;
  for (const auto index : dof_handler.locally_owned_dofs())
    if (prescribed.is_element(index))
      x_free(index) = 0.;
  u.update_ghost_values();
  x_free.update_ghost_values();
  reference = 0.;

  const QGaussSimplex<dim> quadrature(degree + 1);
  FEValues<dim>            fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const unsigned int       n_dofs_per_cell = fe.n_dofs_per_cell();
  std::vector<types::global_dof_index> indices(n_dofs_per_cell);
  Vector<double>                       local(n_dofs_per_cell);
  const FEValuesExtractors::Vector     displacement(0);
  std::vector<Tensor<2, dim>>          gradients(quadrature.size()), gradients_x(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u, gradients);
        fe_values[displacement].get_function_gradients(x_free, gradients_x);
        local = 0.;
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const Tensor<2, dim> dP = material.linearized_stress(gradients[q], gradients_x[q]);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              local(i) +=
                scalar_product(dP, fe_values[displacement].gradient(i, q)) * fe_values.JxW(q);
          }
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          if (!is_fixed(indices[i]))
            reference(indices[i]) += local(i);
      }
  reference.compress(VectorOperation::add);

  double error = 0., norm = 0.;
  for (const auto index : dof_handler.locally_owned_dofs())
    {
      const double a_x = is_fixed(index) ? x(index) : reference(index);
      error += (b(index) - a_x) * (b(index) - a_x);
      norm += b(index) * b(index);
    }
  error = std::sqrt(Utilities::MPI::sum(error, comm));
  norm  = std::sqrt(Utilities::MPI::sum(norm, comm));
  if (norm > 0. && error < 1e-8 * norm)
    deallog << "solution OK" << std::endl;
  else
    deallog << "solution: relative residual " << error / norm << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  const MaterialSvk   svk{1.7, 0.6};
  const MaterialOgden ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  // 15, 17, 29 and 49 iterations
  test<2>("svk", svk, 20);
  test<3>("svk", svk, 22);
  test<2>("ogden folded", ogden, 36);
  test<3>("ogden folded", ogden, 60);
}
