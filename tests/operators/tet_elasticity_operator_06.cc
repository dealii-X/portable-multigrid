// Linearization data stored in float and shared: a double
// Portable::TetElasticityOperator stores the data at u
// (evaluate_residual_and_linearize()), a float operator on the same mesh gets
// it with set_linearization_values(). vmult_linearized() of both against the
// tangent assembled with FEValues and Material::linearized_stress() at u.

#define PORTABLE_ELASTICITY_LINEARIZATION_SINGLE_PRECISION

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

class Direction : public Function<dim>
{
public:
  Direction()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return std::cos(p[c] + 2. * p[(c + 2) % dim]) * p[0];
  }
};



// op.vmult_linearized(src) at u, on the host
template <typename Operator>
HostVector
apply(const Operator &op, const HostVector &u, const HostVector &src)
{
  using Number       = typename Operator::VectorType::value_type;
  using DeviceVector = typename Operator::VectorType;
  DeviceVector u_device, src_device, dst_device;
  op.initialize_dof_vector(u_device);
  op.initialize_dof_vector(src_device);
  op.initialize_dof_vector(dst_device);
  LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(u_device.get_partitioner());
  for (const auto index : u.locally_owned_elements())
    host(index) = u(index);
  u_device.import_elements(host, VectorOperation::insert);
  for (const auto index : src.locally_owned_elements())
    host(index) = src(index);
  src_device.import_elements(host, VectorOperation::insert);

  op.vmult_linearized(dst_device, src_device, u_device);
  host.import_elements(dst_device, VectorOperation::insert);
  HostVector result(u.locally_owned_elements(), u.get_mpi_communicator());
  for (const auto index : u.locally_owned_elements())
    result(index) = host(index);
  return result;
}



template <int degree, template <typename> class Material>
void
test(const std::string      &name,
     const Material<double> &material,
     const Material<float>  &material_float)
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
  VectorTools::interpolate_boundary_values(
    mapping, dof_handler, 0, Functions::ZeroFunction<dim>(dim), constraints);
  constraints.close();
  AffineConstraints<float> constraints_float;
  constraints_float.copy_from(constraints);

  using OperatorDouble = Portable::TetElasticityOperator<degree, double, Material<double>>;
  using OperatorFloat  = Portable::TetElasticityOperator<degree, float, Material<float>>;
  static_assert(std::is_same_v<typename OperatorDouble::StoredData::ViewType,
                               typename OperatorFloat::StoredData::ViewType>);
  OperatorDouble op_double(dof_handler, constraints, material);
  OperatorFloat  op_float(dof_handler, constraints_float, material_float);

  // u and the direction with zero on the constrained DoFs
  HostVector u(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement(), u);
  constraints.set_zero(u);
  HostVector src(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Direction(), src);
  constraints.set_zero(src);
  u.update_ghost_values();
  src.update_ghost_values();

  const Quadrature<dim> quadrature = QGaussSimplex<dim>(degree + 1);
  HostVector            reference(dof_handler.locally_owned_dofs(), relevant, comm);
  FEValues<dim>         fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const unsigned int    n_dofs_per_cell = fe.n_dofs_per_cell();
  std::vector<types::global_dof_index> indices(n_dofs_per_cell);
  Vector<double>                       local(n_dofs_per_cell);
  const FEValuesExtractors::Vector     displacement(0);
  std::vector<Tensor<2, dim>>          gradients(quadrature.size()), directions(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u, gradients);
        fe_values[displacement].get_function_gradients(src, directions);
        local = 0.;
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const Tensor<2, dim> stress = material.linearized_stress(gradients[q], directions[q]);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              local(i) +=
                scalar_product(stress, fe_values[displacement].gradient(i, q)) * fe_values.JxW(q);
          }
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          if (!constraints.is_constrained(indices[i]))
            reference(indices[i]) += local(i);
      }
  reference.compress(VectorOperation::add);
  u.zero_out_ghost_values();
  src.zero_out_ghost_values();

  // the data stored once, by the double operator
  {
    typename OperatorDouble::VectorType u_device, residual;
    op_double.initialize_dof_vector(u_device);
    op_double.initialize_dof_vector(residual);
    HostVector host(u_device.get_partitioner());
    host.copy_locally_owned_data_from(u);
    u_device.import_elements(host, VectorOperation::insert);
    op_double.evaluate_residual_and_linearize(residual, u_device);
  }
  op_float.set_linearization_values(op_double.get_linearization_values());
  const bool shared =
    op_float.get_linearization_values().data() == op_double.get_linearization_values().data();

  deallog << name << ", degree = " << degree << ", cells = " << tria.n_global_active_cells()
          << ", dofs = " << dof_handler.n_dofs() << ", stored "
          << OperatorDouble::n_linearization_components << " floats per point, shared "
          << (Utilities::MPI::min(shared ? 1u : 0u, comm) == 1 ? "yes" : "no") << std::endl;

  const HostVector result_double = apply(op_double, u, src);
  const HostVector result_float  = apply(op_float, u, src);

  // constrained DoFs: dst = src = 0
  double norm = 0., error_double = 0., error_float = 0.;
  for (const auto index : dof_handler.locally_owned_dofs())
    {
      norm         = std::max(norm, std::abs(reference(index)));
      error_double = std::max(error_double, std::abs(result_double(index) - reference(index)));
      error_float  = std::max(error_float, std::abs(result_float(index) - reference(index)));
    }
  norm         = Utilities::MPI::max(norm, comm);
  error_double = Utilities::MPI::max(error_double, comm) / norm;
  error_float  = Utilities::MPI::max(error_float, comm) / norm;

  // the data rounded to float (errors 3e-9 .. 6e-8); float arithmetic (1e-7
  // .. 5e-7)
  deallog << "double operator, float data: "
          << (error_double < 1e-6 ? std::string("OK") : std::to_string(error_double)) << std::endl;
  deallog << "float operator, shared data: "
          << (error_float < 1e-5 ? std::string("OK") : std::to_string(error_float)) << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  test<1, MaterialSvk>("svk", {1.7, 0.6}, {1.7f, 0.6f});
  test<2, MaterialSvk>("svk", {1.7, 0.6}, {1.7f, 0.6f});
  test<3, MaterialSvk>("svk", {1.7, 0.6}, {1.7f, 0.6f});
  test<1, MaterialOgden5>("ogden folded",
                          {6.24, 16.714, 935., 4.456, 2.1e4},
                          {6.24f, 16.714f, 935.f, 4.456f, 2.1e4f});
  test<2, MaterialOgden5>("ogden folded",
                          {6.24, 16.714, 935., 4.456, 2.1e4},
                          {6.24f, 16.714f, 935.f, 4.456f, 2.1e4f});
  test<3, MaterialOgden5>("ogden folded",
                          {6.24, 16.714, 935., 4.456, 2.1e4},
                          {6.24f, 16.714f, 935.f, 4.456f, 2.1e4f});
}
