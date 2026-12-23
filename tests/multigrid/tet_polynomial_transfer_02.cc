// Portable::TetPolynomialTransfer with periodicity in all directions, the
// vertex at the centre fixed, and some masters and other DoFs fixed only in
// the constraints of the transfer (the prescribed DoFs of TangentPMG):
// - prolongate_and_add() against the nodal interpolation, on the host, of
//   the coarse function with the values of the masters at the slaves
// - restrict_and_add() as the transpose of that, entry by entry
// - interpolate() against the nodal interpolation of the fine function
// The vectors are large at the slaves, which nothing may read; the slaves of
// the results are left unchanged.

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_tools.h>

#include <deal.II/lac/full_matrix.h>

#include "../tests.h"

#include "../operators/periodic_tet_util.h"
#include "multigrid/portable_tet_polynomial_transfer.h"
#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;
using namespace periodic_tet_test;

using VectorType = LinearAlgebra::distributed::Vector<double, MemorySpace::Default>;
using Material   = Portable::LinearElasticMaterial<dim, double>;

// the nodal interpolation of u from dof_handler_1 to dof_handler_2
Vector<double>
interpolate(const DoFHandler<dim> &dof_handler_1,
            const Vector<double>  &u,
            const DoFHandler<dim> &dof_handler_2)
{
  const FiniteElement<dim> &fe_1 = dof_handler_1.get_fe(), &fe_2 = dof_handler_2.get_fe();
  // value of the shape functions of fe_1 at the nodes of fe_2
  FullMatrix<double> matrix(fe_2.n_dofs_per_cell(), fe_1.n_dofs_per_cell());
  for (unsigned int i = 0; i < matrix.m(); ++i)
    for (unsigned int j = 0; j < matrix.n(); ++j)
      matrix(i, j) = fe_1.shape_value_component(j,
                                                fe_2.unit_support_point(i),
                                                fe_2.system_to_component_index(i).first);
  const IndexSet                       owned = dof_handler_2.locally_owned_dofs();
  Vector<double>                       result(dof_handler_2.n_dofs());
  Vector<double>                       u_1(fe_1.n_dofs_per_cell()), u_2(fe_2.n_dofs_per_cell());
  std::vector<types::global_dof_index> indices_1(u_1.size()), indices_2(u_2.size());
  for (const auto &cell : dof_handler_1.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(indices_1);
        cell->as_dof_handler_iterator(dof_handler_2)->get_dof_indices(indices_2);
        u.extract_subvector_to(indices_1.begin(), indices_1.end(), u_1.begin());
        matrix.vmult(u_2, u_1);
        for (unsigned int i = 0; i < indices_2.size(); ++i)
          if (owned.is_element(indices_2[i]))
            result[indices_2[i]] = u_2[i];
      }
  Utilities::MPI::sum(result, MPI_COMM_WORLD, result);
  return result;
}



template <int p_coarse, int p_fine>
void
test()
{
  deallog << "p_coarse = " << p_coarse << ", p_fine = " << p_fine << std::endl;

  parallel::fullydistributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  create_box(tria, 4);

  const FESystem<dim> fe_coarse(FE_SimplexP<dim>{p_coarse}, dim),
    fe_fine(FE_SimplexP<dim>{p_fine}, dim);
  DoFHandler<dim> dof_handler_coarse(tria), dof_handler_fine(tria);
  dof_handler_coarse.distribute_dofs(fe_coarse);
  dof_handler_fine.distribute_dofs(fe_fine);
  const IndexSet owned_coarse = dof_handler_coarse.locally_owned_dofs();
  const IndexSet owned_fine   = dof_handler_fine.locally_owned_dofs();

  // of the operator, and with the prescribed DoFs fixed
  const auto setup = [](const DoFHandler<dim>     &dof_handler,
                        AffineConstraints<double> &constraints,
                        AffineConstraints<double> &transfer_constraints)
  {
    IndexSet prescribed;
    make_constraints(dof_handler, 11, constraints, prescribed);
    transfer_constraints.reinit(dof_handler.locally_owned_dofs(),
                                DoFTools::extract_locally_relevant_dofs(dof_handler));
    transfer_constraints.merge(constraints);
    for (const auto i : prescribed)
      transfer_constraints.add_line(i);
    transfer_constraints.close();
  };
  AffineConstraints<double> constraints_coarse, transfer_coarse, constraints_fine, transfer_fine;
  setup(dof_handler_coarse, constraints_coarse, transfer_coarse);
  setup(dof_handler_fine, constraints_fine, transfer_fine);

  using deformed_mesh_test::gather_constraints;
  const auto op_coarse_all = gather_constraints(constraints_coarse, owned_coarse);
  const auto op_fine_all   = gather_constraints(constraints_fine, owned_fine);
  const auto all_coarse    = gather_constraints(transfer_coarse, owned_coarse);
  const auto all_fine      = gather_constraints(transfer_fine, owned_fine);
  deallog << "dofs coarse = " << dof_handler_coarse.n_dofs()
          << ", fine = " << dof_handler_fine.n_dofs()
          << ", constrained coarse = " << op_coarse_all.n_constraints()
          << ", fine = " << op_fine_all.n_constraints()
          << ", with prescribed coarse = " << all_coarse.n_constraints()
          << ", fine = " << all_fine.n_constraints() << std::endl;

  const Material                                                    material{1.7, 0.6};
  const Portable::TetElasticityOperator<p_coarse, double, Material> op_coarse(dof_handler_coarse,
                                                                              constraints_coarse,
                                                                              material);
  const Portable::TetElasticityOperator<p_fine, double, Material>   op_fine(dof_handler_fine,
                                                                          constraints_fine,
                                                                          material);
  Portable::TetPolynomialTransfer<p_coarse, p_fine, double>         transfer;
  transfer.reinit(op_coarse, op_fine, transfer_coarse, transfer_fine);

  const auto source = [](const AffineConstraints<double> &constraints, const unsigned int n)
  {
    Vector<double> u(n);
    for (unsigned int i = 0; i < n; ++i)
      u[i] = (constraints.is_constrained(i) ? 5. : 1.) * std::sin(1.3 * i + 0.2);
    return u;
  };
  const Vector<double> u = source(op_coarse_all, dof_handler_coarse.n_dofs());
  const Vector<double> v = source(op_fine_all, dof_handler_fine.n_dofs());

  VectorType coarse, fine, result_coarse, result_fine;
  op_coarse.initialize_dof_vector(coarse);
  op_coarse.initialize_dof_vector(result_coarse);
  op_fine.initialize_dof_vector(fine);
  op_fine.initialize_dof_vector(result_fine);
  to_device(coarse, u, owned_coarse);
  to_device(fine, v, owned_fine);

  const auto report = [](const std::string &name, Vector<double> result, const Vector<double> &ref)
  {
    result -= ref;
    const double error = result.linfty_norm() / ref.linfty_norm();
    if (ref.linfty_norm() > 0. && error < 1e-13)
      deallog << name << " OK" << std::endl;
    else
      deallog << name << " relative error " << error << std::endl;
  };

  const auto prolongate = [&](Vector<double> w)
  {
    all_coarse.set_zero(w);
    all_coarse.distribute(w);
    Vector<double> result = interpolate(dof_handler_coarse, w, dof_handler_fine);
    all_fine.set_zero(result);
    return result;
  };

  // adds to 1
  result_fine = 1.;
  transfer.prolongate_and_add(result_fine, coarse);
  Vector<double> reference_fine = prolongate(u);
  for (double &value : reference_fine)
    value += 1.;
  report("prolongate_and_add", to_host(result_fine, owned_fine), reference_fine);

  // the columns of P; coarse DoFs without a constraint only
  Vector<double> reference_coarse(dof_handler_coarse.n_dofs());
  for (unsigned int j = 0; j < reference_coarse.size(); ++j)
    if (!all_coarse.is_constrained(j) && (p_coarse == 1 || j % 7 == 0))
      {
        Vector<double> unit(reference_coarse.size());
        unit[j]             = 1.;
        reference_coarse[j] = prolongate(unit) * v;
      }
  result_coarse = 0.;
  transfer.restrict_and_add(result_coarse, fine);
  {
    Vector<double> result = to_host(result_coarse, owned_coarse);
    for (unsigned int j = 0; j < result.size(); ++j)
      if (p_coarse > 1 && j % 7 != 0 && !all_coarse.is_constrained(j))
        result[j] = 0.;
    report("restrict_and_add", result, reference_coarse);
  }

  // the fixed DoFs with their values, slaves of the result unchanged
  Vector<double> state = v;
  for (const auto &line : op_fine_all.get_lines())
    if (!line.entries.empty())
      state[line.index] = v[line.entries[0].first];
  reference_coarse = interpolate(dof_handler_fine, state, dof_handler_coarse);
  for (const auto &line : op_coarse_all.get_lines())
    if (!line.entries.empty())
      reference_coarse[line.index] = -1.;
  result_coarse = -1.;
  transfer.interpolate(result_coarse, fine);
  report("interpolate", to_host(result_coarse, owned_coarse), reference_coarse);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  test<1, 2>();
  test<2, 3>();
  test<1, 3>();
}
