// Portable::TetElasticityOperator::integrate_stress(): the integrals of
// P(grad u), of 1 and of det(F) on a deformed mesh against FEValues with
// Material::stress().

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

#include <array>
#include <iomanip>
#include <string>

#include "../tests.h"

#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;

constexpr int dim = 3;

template <typename Number>
using MaterialSvk = Portable::SaintVenantKirchhoffMaterial<dim, Number>;
template <typename Number>
using MaterialOgden5 = Portable::OgdenMaterial<dim,
                                               Number,
                                               Portable::EigenSolver::closed_form,
                                               Portable::OgdenLinearization::folded>;

using HostVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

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



template <int degree, template <typename> class Material>
void
test(const std::string &name, const Material<double> &material)
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  // 135 tetrahedra, in blocks of consecutive cells per rank
  Triangulation<dim> serial;
  GridGenerator::subdivided_hyper_cube_with_simplices(serial, 3, 0., 1., true);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> result = p;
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

  // no constraints: u everywhere as interpolated
  const IndexSet            relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  AffineConstraints<double> constraints(dof_handler.locally_owned_dofs(), relevant);
  constraints.close();

  using Operator = Portable::TetElasticityOperator<degree, double, Material<double>>;
  Operator op(dof_handler, constraints, material);

  HostVector u(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement(), u);
  u.update_ghost_values();

  constexpr unsigned int     n_sums = dim * dim + 2;
  std::array<double, n_sums> reference{};
  const Quadrature<dim>      quadrature = QGaussSimplex<dim>(degree + 1);
  FEValues<dim> fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector displacement(0);
  std::vector<Tensor<2, dim>>      gradients(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u, gradients);
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const Tensor<2, dim> P = material.stress(gradients[q]);
            Tensor<2, dim>       F = gradients[q];
            for (unsigned int d = 0; d < dim; ++d)
              F[d][d] += 1.;
            for (unsigned int d = 0; d < dim; ++d)
              for (unsigned int e = 0; e < dim; ++e)
                reference[d * dim + e] += P[d][e] * fe_values.JxW(q);
            reference[dim * dim] += fe_values.JxW(q);
            reference[dim * dim + 1] += determinant(F) * fe_values.JxW(q);
          }
      }
  for (double &value : reference)
    value = Utilities::MPI::sum(value, comm);
  u.zero_out_ghost_values();

  typename Operator::VectorType u_device;
  op.initialize_dof_vector(u_device);
  HostVector host(u_device.get_partitioner());
  host.copy_locally_owned_data_from(u);
  u_device.import_elements(host, VectorOperation::insert);
  const std::array<double, n_sums> result = op.integrate_stress(u_device);

  // P relative to its largest entry, the volumes relative to themselves
  double P_norm = 0., P_error = 0.;
  for (unsigned int k = 0; k < dim * dim; ++k)
    {
      P_norm  = std::max(P_norm, std::abs(reference[k]));
      P_error = std::max(P_error, std::abs(result[k] - reference[k]));
    }
  const double volume_error =
    std::max(std::abs(result[dim * dim] - reference[dim * dim]) / reference[dim * dim],
             std::abs(result[dim * dim + 1] - reference[dim * dim + 1]) / reference[dim * dim + 1]);

  deallog << name << ", degree = " << degree << ", cells = " << tria.n_global_active_cells()
          << ", volume " << std::setprecision(6) << reference[dim * dim] << " -> "
          << reference[dim * dim + 1] << std::endl;
  deallog << "P: "
          << (P_error / P_norm < 1e-12 ? std::string("OK") : std::to_string(P_error / P_norm))
          << ", volumes: "
          << (volume_error < 1e-12 ? std::string("OK") : std::to_string(volume_error)) << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  test<1, MaterialSvk>("svk", {1.7, 0.6});
  test<2, MaterialSvk>("svk", {1.7, 0.6});
  test<3, MaterialSvk>("svk", {1.7, 0.6});
  test<1, MaterialOgden5>("ogden folded", {6.24, 16.714, 935., 4.456, 2.1e4});
  test<2, MaterialOgden5>("ogden folded", {6.24, 16.714, 935., 4.456, 2.1e4});
  test<3, MaterialOgden5>("ogden folded", {6.24, 16.714, 935., 4.456, 2.1e4});
}
