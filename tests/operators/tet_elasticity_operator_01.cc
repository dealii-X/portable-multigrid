// Portable::TetElasticityOperator::vmult() against the residual
// (grad v, P(grad u)) assembled with FEValues, FESystem(FE_SimplexP(degree), 3)
// on a cube of straight tetrahedra with moved vertices, split between the
// ranks, u = 0 on the face x = 0 (which stays plane): linear, Saint Venant-Kirchhoff and Ogden
// materials, the default layout of the threads of each degree and the
// other ones for degree 2.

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

#include <deal.II/numerics/vector_tools.h>

#include <string>

#include "../tests.h"

#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;

constexpr int dim = 3;

using MaterialLinear = Portable::LinearElasticMaterial<dim, double>;
using MaterialSvk    = Portable::SaintVenantKirchhoffMaterial<dim, double>;
using MaterialOgden  = Portable::OgdenMaterial<dim, double>;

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



template <int          degree,
          unsigned int nq,
          typename Material,
          Benchmark::TetLayout layout = Portable::default_tet_layout<degree>>
void
test(const std::string &name, const Material &material, const Quadrature<dim> &quadrature)
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  // 135 tetrahedra, in blocks of consecutive cells per rank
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

  const FESystem<dim> fe(FE_SimplexP<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingFE<dim> mapping(FE_SimplexP<dim>{1});

  const IndexSet            relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  AffineConstraints<double> constraints(dof_handler.locally_owned_dofs(), relevant);
  // by the support points: the faces of the ghost cells towards the cells
  // of other ranks are boundary faces of this rank's triangulation
  for (const auto &[index, point] : DoFTools::map_dofs_to_support_points(mapping, dof_handler))
    if (relevant.is_element(index) && std::abs(point[0]) < 1e-12)
      constraints.add_constraint(index, {}, 0.);
  constraints.close();

  // the default quadrature through the constructor without one
  using Operator    = Portable::TetElasticityOperator<degree, double, Material, nq, layout>;
  const Operator op = (nq == Portable::default_tet_n_q_points<degree>) ?
                        Operator(dof_handler, constraints, material) :
                        Operator(dof_handler, constraints, quadrature, material);

  // u with zero on the constrained DoFs
  HostVector u(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement(), u);
  constraints.set_zero(u);
  u.update_ghost_values();

  HostVector         reference(dof_handler.locally_owned_dofs(), relevant, comm);
  FEValues<dim>      fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const unsigned int n_dofs_per_cell = fe.n_dofs_per_cell();
  std::vector<types::global_dof_index> indices(n_dofs_per_cell);
  Vector<double>                       local(n_dofs_per_cell);
  const FEValuesExtractors::Vector     displacement(0);
  std::vector<Tensor<2, dim>>          gradients(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u, gradients);
        local = 0.;
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const Tensor<2, dim> P = material.stress(gradients[q]);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              local(i) +=
                scalar_product(P, fe_values[displacement].gradient(i, q)) * fe_values.JxW(q);
          }
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          if (!constraints.is_constrained(indices[i]))
            reference(indices[i]) += local(i);
      }
  reference.compress(VectorOperation::add);
  u.zero_out_ghost_values();

  DeviceVector u_device, result_device;
  op.initialize_dof_vector(u_device);
  op.initialize_dof_vector(result_device);
  HostVector u_op(u_device.get_partitioner()), result(u_device.get_partitioner());
  u_op.copy_locally_owned_data_from(u);
  u_device.import_elements(u_op, VectorOperation::insert);

  op.vmult(result_device, u_device);
  result.import_elements(result_device, VectorOperation::insert);

  double error = 0., norm = 0.;
  for (const auto index : dof_handler.locally_owned_dofs())
    {
      // the operator is the identity on the constrained DoFs
      const double expected = constraints.is_constrained(index) ? u(index) : reference(index);
      error                 = std::max(error, std::abs(result(index) - expected));
      norm                  = std::max(norm, std::abs(expected));
    }
  error = Utilities::MPI::max(error, comm);
  norm  = Utilities::MPI::max(norm, comm);

  unsigned int n_constrained = 0;
  for (const auto index : dof_handler.locally_owned_dofs())
    if (constraints.is_constrained(index))
      ++n_constrained;

  const std::string layout_name = layout == Benchmark::TetLayout::benchmark ?
                                    "benchmark" :
                                    (layout == Benchmark::TetLayout::packed ? "packed" : "element");
  deallog << name << ", degree = " << degree << ", n_q_points = " << nq << ", layout "
          << layout_name << ", cells = " << tria.n_global_active_cells()
          << ", dofs = " << dof_handler.n_dofs()
          << ", constrained = " << Utilities::MPI::sum(n_constrained, comm) << std::endl;

  // Ogden: exponent 16.7
  const double tolerance = std::is_same_v<Material, MaterialOgden> ? 1e-10 : 1e-12;
  if (norm > 0. && error < tolerance * norm)
    deallog << "OK" << std::endl;
  else
    deallog << "relative error " << error / norm << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  const MaterialLinear linear{1.7, 0.6};
  const MaterialSvk    svk{1.7, 0.6};
  const MaterialOgden  ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  test<1, 1>("linear", linear, QGaussSimplex<dim>(1));
  test<2, 6>("linear", linear, QGaussSimplex<dim>(2));
  test<3, 14>("linear", linear, QGaussSimplex<dim>(3));
  test<1, 6>("svk", svk, QGaussSimplex<dim>(2));
  test<2, 14>("svk", svk, QGaussSimplex<dim>(3));
  test<3, 35>("svk", svk, QGaussSimplex<dim>(4));
  test<2, 14>("ogden", ogden, QGaussSimplex<dim>(3));
  test<3, 14>("ogden", ogden, QGaussSimplex<dim>(3));

  test<2, 14, MaterialSvk, Benchmark::TetLayout::benchmark>("svk", svk, QGaussSimplex<dim>(3));
  test<2, 14, MaterialSvk, Benchmark::TetLayout::packed>("svk", svk, QGaussSimplex<dim>(3));
}
