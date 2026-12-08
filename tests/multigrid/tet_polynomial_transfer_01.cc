// Portable::TetPolynomialTransfer between two TetElasticityOperator levels
// on a parallel::fullydistributed::Triangulation of 135 tetrahedra, zero
// Dirichlet values on the face x = 0:
// - prolongate_and_add() against FETools::interpolate() of the coarse
//   function into the fine space
// - restrict_and_add() as its transpose, (R v, u) = (v, P u) with that
//   reference P u, for a v that is not zero on the constrained DoFs
// - interpolate() against FETools::interpolate() of the fine function into
//   the coarse space, for a state that is not zero on the constrained DoFs

#include <deal.II/base/mpi.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "../operators/deformed_mesh_util.h"
#include "multigrid/portable_tet_polynomial_transfer.h"
#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

constexpr int dim = 3;

using Number     = double;
using VectorType = DeviceVectorType<Number>;
using HostVector = LinearAlgebra::distributed::Vector<Number, MemorySpace::Host>;
using Material   = Portable::LinearElasticMaterial<dim, Number>;

// with the ghost values of the locally relevant DoFs
HostVector
to_host(const DoFHandler<dim> &dof_handler, const VectorType &vec)
{
  HostVector                             host(dof_handler.locally_owned_dofs(),
                  DoFTools::extract_locally_relevant_dofs(dof_handler),
                  MPI_COMM_WORLD);
  LinearAlgebra::ReadWriteVector<Number> rw(dof_handler.locally_owned_dofs());
  rw.import_elements(vec, VectorOperation::insert);
  host.import_elements(rw, VectorOperation::insert);
  host.update_ghost_values();
  return host;
}



void
to_device(VectorType &vec, const DoFHandler<dim> &dof_handler, const HostVector &host)
{
  LinearAlgebra::ReadWriteVector<Number> rw(dof_handler.locally_owned_dofs());
  rw.import_elements(host, VectorOperation::insert);
  vec.import_elements(rw, VectorOperation::insert);
}



template <int p_coarse, int p_fine>
void
test()
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  deallog << "p_coarse = " << p_coarse << ", p_fine = " << p_fine << std::endl;

  // in blocks of consecutive cells per rank
  Triangulation<dim> serial;
  GridGenerator::subdivided_hyper_cube_with_simplices(serial, 3, 0., 1., true);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> result = p;
      // the face x = 0 stays in its plane
      result[0] *= 1. + 0.05 * std::sin(2. * p[1]) * p[2];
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

  const FESystem<dim> fe_coarse(FE_SimplexP<dim>{p_coarse}, dim),
    fe_fine(FE_SimplexP<dim>{p_fine}, dim);
  DoFHandler<dim> dof_handler_coarse(tria), dof_handler_fine(tria);
  dof_handler_coarse.distribute_dofs(fe_coarse);
  dof_handler_fine.distribute_dofs(fe_fine);
  const MappingFE<dim> mapping(FE_SimplexP<dim>{1});

  const auto make_constraints = [&](const DoFHandler<dim> &dof_handler)
  {
    AffineConstraints<Number> constraints(dof_handler.locally_owned_dofs(),
                                          DoFTools::extract_locally_relevant_dofs(dof_handler));
    VectorTools::interpolate_boundary_values(
      mapping, dof_handler, 0, Functions::ZeroFunction<dim, Number>(dim), constraints);
    constraints.close();
    return constraints;
  };
  const AffineConstraints<Number> constraints_coarse = make_constraints(dof_handler_coarse);
  const AffineConstraints<Number> constraints_fine   = make_constraints(dof_handler_fine);
  AffineConstraints<Number>       no_constraints;
  no_constraints.close();

  const Material                                                    material{1.7, 0.6};
  const Portable::TetElasticityOperator<p_coarse, Number, Material> op_coarse(dof_handler_coarse,
                                                                              constraints_coarse,
                                                                              material);
  const Portable::TetElasticityOperator<p_fine, Number, Material>   op_fine(dof_handler_fine,
                                                                          constraints_fine,
                                                                          material);

  Portable::TetPolynomialTransfer<p_coarse, p_fine, Number> transfer;
  transfer.reinit(op_coarse, op_fine, constraints_coarse, constraints_fine);

  VectorType u_coarse, r_coarse, state_coarse, state_coarse_ref, v_fine, p_fine_vec, p_fine_ref;
  op_coarse.initialize_dof_vector(u_coarse);
  op_coarse.initialize_dof_vector(r_coarse);
  op_coarse.initialize_dof_vector(state_coarse);
  op_coarse.initialize_dof_vector(state_coarse_ref);
  op_fine.initialize_dof_vector(v_fine);
  op_fine.initialize_dof_vector(p_fine_vec);
  op_fine.initialize_dof_vector(p_fine_ref);

  fill_source(u_coarse, dof_handler_coarse.locally_owned_dofs(), &constraints_coarse);
  fill_source(v_fine, dof_handler_fine.locally_owned_dofs());

  deallog << "n_dofs coarse = " << dof_handler_coarse.n_dofs()
          << ", fine = " << dof_handler_fine.n_dofs() << std::endl;

  // twice: adds
  p_fine_vec = 0.;
  transfer.prolongate_and_add(p_fine_vec, u_coarse);
  transfer.prolongate_and_add(p_fine_vec, u_coarse);
  p_fine_vec *= 0.5;
  {
    const HostVector u_host = to_host(dof_handler_coarse, u_coarse);
    HostVector       p_host(dof_handler_fine.locally_owned_dofs(),
                      DoFTools::extract_locally_relevant_dofs(dof_handler_fine),
                      comm);
    FETools::interpolate(dof_handler_coarse, u_host, dof_handler_fine, no_constraints, p_host);
    for (const auto i : dof_handler_fine.locally_owned_dofs())
      if (constraints_fine.is_constrained(i))
        p_host(i) = 0.;
    to_device(p_fine_ref, dof_handler_fine, p_host);
  }
  report("prolongate_and_add", relative_l2_difference(p_fine_vec, p_fine_ref), 1e-13);

  r_coarse = 0.;
  transfer.restrict_and_add(r_coarse, v_fine);
  // relative to the size of the terms of the sums
  const double r_u = r_coarse * u_coarse;
  report("restrict_and_add",
         std::abs(r_u - v_fine * p_fine_ref) / (r_coarse.l2_norm() * u_coarse.l2_norm()),
         1e-13);
  {
    LinearAlgebra::ReadWriteVector<Number> rw(dof_handler_coarse.locally_owned_dofs());
    rw.import_elements(r_coarse, VectorOperation::insert);
    double constrained = 0.;
    for (const auto i : dof_handler_coarse.locally_owned_dofs())
      if (constraints_coarse.is_constrained(i))
        constrained = std::max(constrained, std::abs(rw(i)));
    report("restrict_and_add, constrained DoFs", Utilities::MPI::max(constrained, comm), 0.);
  }

  // the fine state: v_fine
  state_coarse = -1.;
  transfer.interpolate(state_coarse, v_fine);
  {
    const HostVector v_host = to_host(dof_handler_fine, v_fine);
    HostVector       s_host(dof_handler_coarse.locally_owned_dofs(),
                      DoFTools::extract_locally_relevant_dofs(dof_handler_coarse),
                      comm);
    FETools::interpolate(dof_handler_fine, v_host, dof_handler_coarse, no_constraints, s_host);
    to_device(state_coarse_ref, dof_handler_coarse, s_host);
  }
  report("interpolate", relative_l2_difference(state_coarse, state_coarse_ref), 1e-13);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  mpi_initlog();

  test<1, 2>();
  test<2, 3>();
  test<1, 3>();
}
