#ifndef tests_tet_tangent_pmg_periodic_util_h
#define tests_tet_tangent_pmg_periodic_util_h

// test(): TangentPMG on tetrahedra for a periodic box: u = H X + w, w = 0 at
// the vertex at the centre and prescribed on some masters and other DoFs. H
// is set after the setup (set_macroscopic_gradient()), w is large at the
// slaves, which nothing may read. CG with one V-cycle as the preconditioner:
// the solution is checked with the tangent of an FEValues loop between
// AffineConstraints::distribute() and condense(), the iterations against a
// bound 20 % above the larger number on 1 to 7 ranks.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>

#include <string>

#include "../tests.h"

#include "../../source/newton_elasticity/tangent_pmg_tet.h"
#include "../operators/periodic_tet_util.h"

using namespace dealii;
using namespace periodic_tet_test;

using Svk      = Portable::SaintVenantKirchhoffMaterial<dim, double>;
using Material = Portable::AffineGradientMaterial<dim, double, Svk>;

using DeviceVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Default>;



template <int degree>
void
test(const unsigned int n_subdivisions,
     const CoarseSolver coarse_solver,
     const std::string &assembly,
     const unsigned int max_iterations)
{
  parallel::fullydistributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  create_box(tria, n_subdivisions);

  const FESystem<dim> fe(FE_SimplexP<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const IndexSet     owned = dof_handler.locally_owned_dofs();
  const unsigned int n     = dof_handler.n_dofs();

  // prescribed: the corner, the same on every level
  const auto level_setup = [](const DoFHandler<dim>     &level_dof_handler,
                              AffineConstraints<double> &level_constraints,
                              IndexSet                  &prescribed)
  {
    make_constraints(level_dof_handler, 0, level_constraints, prescribed);
    for (const auto &cell : level_dof_handler.active_cell_iterators())
      if (!cell->is_artificial())
        for (const unsigned int v : cell->vertex_indices())
          {
            // the eight corners are moved by the same displacement
            Point<dim> corner = cell->vertex(v);
            bool       found  = true;
            for (unsigned int d = 0; d < dim; ++d)
              {
                const double x = corner[d] - 0.03 * std::sin(1. * d);
                found          = found && (std::abs(x) < 1e-10 || std::abs(x - 1.) < 1e-10);
              }
            if (found)
              for (unsigned int c = 0; c < dim; ++c)
                if (!level_constraints.is_constrained(cell->vertex_dof_index(v, c)))
                  prescribed.add_index(cell->vertex_dof_index(v, c));
          }
  };
  AffineConstraints<double> constraints;
  IndexSet                  prescribed;
  level_setup(dof_handler, constraints, prescribed);
  const auto     all_constraints = deformed_mesh_test::gather_constraints(constraints, owned);
  const IndexSet all_prescribed  = gather_index_set(prescribed, owned);
  AssertDimension(all_prescribed.n_elements(), dim);

  Tensor<2, dim> H;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      H[i][j] = (i == j) ? 0.1 / (1. + i) : 0.02 * (1. + i - 2. * j);
  const Svk      svk{1.7, 0.6};
  const Material material(svk, Tensor<2, dim>());

  typename TetTangentLevels<double, Material>::template Operator<degree> fine_level(dof_handler,
                                                                                    constraints,
                                                                                    material,
                                                                                    prescribed);
  TetTangentPMG<double, Material>                                        pmg(
    fine_level, constraints, prescribed, material, material, level_setup, 3, 1e-6, coarse_solver);
  if (coarse_solver != CoarseSolver::cg)
    pmg.set_coarse_assembly(assembly);
  fine_level.set_macroscopic_gradient(H);
  pmg.set_macroscopic_gradient(H);

  Vector<double> w(n), b(n);
  for (unsigned int i = 0; i < n; ++i)
    {
      const bool constrained = all_constraints.is_constrained(i);
      const bool slave       = constrained && !all_constraints.get_constraint_entries(i)->empty();
      w[i] = (slave ? 3. : constrained ? 0. : 0.01 / (degree * n_subdivisions)) * std::sin(1.3 * i);
      b[i] = (constrained || all_prescribed.is_element(i)) ? 0. : std::cos(0.7 * i);
    }
  DeviceVector w_device, b_device, x_device, residual_device;
  for (DeviceVector *v : {&w_device, &b_device, &x_device, &residual_device})
    fine_level.initialize_dof_vector(*v);
  to_device(w_device, w, owned);
  to_device(b_device, b, owned);

  fine_level.linearize(residual_device, w_device);
  pmg.update(w_device);

  deallog << "degrees";
  for (unsigned int l = pmg.n_levels(); l-- > 0;)
    deallog << " " << pmg.degree(l);
  deallog << (coarse_solver == CoarseSolver::cg ? "" : ", " + assembly)
          << ", cells = " << tria.n_global_active_cells() << ", dofs = " << n << std::endl;

  ReductionControl       control(200, 0., 1e-10);
  SolverCG<DeviceVector> cg(control);
  cg.solve(fine_level, x_device, b_device, pmg);
  if (control.last_step() <= max_iterations)
    deallog << "iterations OK" << std::endl;
  else
    deallog << "iterations " << control.last_step() << " > " << max_iterations << std::endl;

  Vector<double> x = to_host(x_device, owned);
  for (const auto i : all_prescribed)
    if (x[i] != 0.)
      deallog << "prescribed DoF not zero" << std::endl;
  all_constraints.distribute(x);
  all_constraints.distribute(w);

  const MappingFE<dim>     mapping(FE_SimplexP<dim>{1});
  const QGaussSimplex<dim> quadrature(degree + 1);
  FEValues<dim>            fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector     displacement(0);
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  std::vector<Tensor<2, dim>>          grad_w(quadrature.size()), grad_x(quadrature.size());
  Vector<double>                       a_x(n);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        cell->get_dof_indices(indices);
        fe_values[displacement].get_function_gradients(w, grad_w);
        fe_values[displacement].get_function_gradients(x, grad_x);
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const Tensor<2, dim> dP = svk.linearized_stress(grad_w[q] + H, grad_x[q]);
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

#endif
