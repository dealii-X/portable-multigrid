// Portable::TetElasticityOperator with prescribed DoFs, those of the face
// x = 1, where u is not zero: the residual reads them and is zero on them,
// the linearized operator is D A D + S (S their indicator, D = 1 - S), its
// diagonal 1 on them; against FEValues with Material::stress() and
// linearized_stress(grad u, .). The setup of tet_elasticity_operator_04.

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

template <Portable::OgdenLinearization level>
using MaterialOgden =
  Portable::OgdenMaterial<dim, double, Portable::EigenSolver::closed_form, level>;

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



class Direction : public Function<dim>
{
public:
  Direction()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return 0.7 * std::sin(3. * p[c] + p[(c + 1) % dim]) + p[(c + 2) % dim];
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
  // On more than one rank this also constrains DoFs on the outer faces of
  // the ghost cells, which are boundary faces of this rank's triangulation
  // with boundary id 0: none of them is a DoF of a locally owned cell.
  VectorTools::interpolate_boundary_values(
    mapping, dof_handler, 0, Functions::ZeroFunction<dim>(dim), constraints);
  constraints.close();

  // the upper face in x, on the cells of this rank and its ghost cells
  IndexSet prescribed(dof_handler.n_dofs());
  {
    std::map<types::global_dof_index, double> values;
    VectorTools::interpolate_boundary_values(
      mapping, dof_handler, 1, Functions::ZeroFunction<dim>(dim), values);
    for (const auto &[index, value] : values)
      prescribed.add_index(index);
  }
  const auto is_fixed = [&](const types::global_dof_index index)
  { return constraints.is_constrained(index) || prescribed.is_element(index); };

  using Operator = Portable::TetElasticityOperator<degree, double, Material, nq, layout>;
  Operator op(dof_handler, constraints, quadrature, material, prescribed);

  // u with zero on the constrained DoFs
  HostVector u(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement(), u);
  constraints.set_zero(u);
  u.update_ghost_values();
  HostVector s(dof_handler.locally_owned_dofs(), relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Direction(), s);
  constraints.set_zero(s);
  // D s
  HostVector s_free(s);
  for (const auto index : dof_handler.locally_owned_dofs())
    if (prescribed.is_element(index))
      s_free(index) = 0.;
  s_free.update_ghost_values();

  HostVector residual(dof_handler.locally_owned_dofs(), relevant, comm), tangent(residual),
    diagonal(residual);
  FEValues<dim>      fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const unsigned int n_dofs_per_cell = fe.n_dofs_per_cell();
  std::vector<types::global_dof_index> indices(n_dofs_per_cell);
  Vector<double> local_residual(n_dofs_per_cell), local_tangent(n_dofs_per_cell),
    local_diagonal(n_dofs_per_cell);
  const FEValuesExtractors::Vector displacement(0);
  std::vector<Tensor<2, dim>>      gradients(quadrature.size()), gradients_s(quadrature.size());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u, gradients);
        fe_values[displacement].get_function_gradients(s_free, gradients_s);
        local_residual = 0.;
        local_tangent  = 0.;
        local_diagonal = 0.;
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const Tensor<2, dim> P  = material.stress(gradients[q]);
            const Tensor<2, dim> dP = material.linearized_stress(gradients[q], gradients_s[q]);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              {
                const Tensor<2, dim> gradient = fe_values[displacement].gradient(i, q);
                local_residual(i) += scalar_product(P, gradient) * fe_values.JxW(q);
                local_tangent(i) += scalar_product(dP, gradient) * fe_values.JxW(q);
                local_diagonal(i) +=
                  scalar_product(material.linearized_stress(gradients[q], gradient), gradient) *
                  fe_values.JxW(q);
              }
          }
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          if (!is_fixed(indices[i]))
            {
              residual(indices[i]) += local_residual(i);
              tangent(indices[i]) += local_tangent(i);
              diagonal(indices[i]) += local_diagonal(i);
            }
      }
  residual.compress(VectorOperation::add);
  tangent.compress(VectorOperation::add);
  diagonal.compress(VectorOperation::add);
  u.zero_out_ghost_values();

  DeviceVector u_device, s_device, result_device, other_device;
  op.initialize_dof_vector(u_device);
  op.initialize_dof_vector(s_device);
  op.initialize_dof_vector(result_device);
  op.initialize_dof_vector(other_device);
  HostVector host(u_device.get_partitioner()), result(u_device.get_partitioner());
  host.copy_locally_owned_data_from(u);
  u_device.import_elements(host, VectorOperation::insert);
  host.copy_locally_owned_data_from(s);
  s_device.import_elements(host, VectorOperation::insert);

  unsigned int n_constrained = 0, n_prescribed = 0;
  for (const auto index : dof_handler.locally_owned_dofs())
    if (constraints.is_constrained(index))
      ++n_constrained;
    else if (prescribed.is_element(index))
      ++n_prescribed;

  const std::string layout_name = layout == Benchmark::TetLayout::benchmark ?
                                    "benchmark" :
                                    (layout == Benchmark::TetLayout::packed ? "packed" : "element");
  deallog << name << ", " << Operator::n_linearization_components
          << " numbers per point, degree = " << degree << ", n_q_points = " << nq << ", layout "
          << layout_name << ", cells = " << tria.n_global_active_cells()
          << ", dofs = " << dof_handler.n_dofs()
          << ", constrained = " << Utilities::MPI::sum(n_constrained, comm)
          << ", prescribed = " << Utilities::MPI::sum(n_prescribed, comm) << std::endl;

  // Ogden: exponent 16.7
  const double tolerance = (name.find("ogden") == 0) ? 1e-10 : 1e-12;
  // on the constrained and prescribed DoFs: the value of fixed, 1 without;
  // zero_prescribed: 0 on the prescribed ones
  const auto compare = [&](const std::string &what,
                           const HostVector  &reference,
                           const HostVector  *fixed,
                           const bool         zero_prescribed = false)
  {
    result.import_elements(result_device, VectorOperation::insert);
    double error = 0., norm = 0.;
    for (const auto index : dof_handler.locally_owned_dofs())
      {
        const double expected =
          (zero_prescribed && prescribed.is_element(index)) ?
            0. :
            (is_fixed(index) ? (fixed != nullptr ? (*fixed)(index) : 1.) : reference(index));
        error = std::max(error, std::abs(result(index) - expected));
        norm  = std::max(norm, std::abs(expected));
      }
    error = Utilities::MPI::max(error, comm);
    norm  = Utilities::MPI::max(norm, comm);
    if (norm > 0. && error < tolerance * norm)
      deallog << what << " OK" << std::endl;
    else
      deallog << what << " relative error " << error / norm << std::endl;
  };

  op.evaluate_residual_and_linearize(result_device, u_device);
  compare("residual", residual, &u, true);

  // a residual elsewhere, as in a line search
  other_device = u_device;
  other_device.add(0.3, s_device);
  op.evaluate_residual(result_device, other_device);

  op.vmult_linearized(result_device, s_device, u_device);
  compare("linearized", tangent, &s);

  op.compute_linearized_diagonal(result_device, u_device);
  compare("diagonal", diagonal, nullptr);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  using Level = Portable::OgdenLinearization;
  using Benchmark::TetLayout;

  const MaterialLinear                 linear{1.7, 0.6};
  const MaterialSvk                    svk{1.7, 0.6};
  const MaterialOgden<Level::gradient> ogden1{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgden<Level::folded>   ogden5{6.24, 16.714, 935., 4.456, 2.1e4};
  // level 0: nothing stored, grad u recomputed from u
  const Portable::RecomputedLinearization<dim, double, MaterialSvk> svk0{svk};

  const QGaussSimplex<dim> q6(2), q14(3), q35(4);

  test<2, 14>("linear", linear, q14);
  test<2, 14>("svk level 0", svk0, q14);
  test<2, 14>("svk", svk, q14);
  test<2, 14>("ogden gradient", ogden1, q14);
  test<1, 6>("ogden folded", ogden5, q6);
  test<2, 14>("ogden folded", ogden5, q14);
  test<3, 35>("ogden folded", ogden5, q35);
  test<2, 14, decltype(ogden5), TetLayout::packed>("ogden folded", ogden5, q14);
  test<3, 35, decltype(ogden5), TetLayout::element>("ogden folded", ogden5, q35);
}
