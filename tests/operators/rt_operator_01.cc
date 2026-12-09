// Portable::RT::RaviartThomasOperatorBase::cell_operator_abstracted() on a
// sheared (affine) mesh against an FEValues reference of
// factor_mass (u, v) + factor_laplace (grad u, grad v).

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_momentum_operator_rt.h"

using namespace dealii;

template <int dim>
Point<dim>
shear(const Point<dim> &p)
{
  if constexpr (dim == 2)
    return Point<dim>(p[0] + 0.30 * p[1], p[1] + 0.15 * p[0]);
  else
    return Point<dim>(p[0] + 0.30 * p[1] + 0.10 * p[2],
                      p[1] + 0.15 * p[0] + 0.20 * p[2],
                      p[2] + 0.05 * p[0] + 0.25 * p[1]);
}



template <int dim>
void
apply_reference(const Mapping<dim>                               &mapping,
                const DoFHandler<dim>                            &dof_handler,
                const unsigned int                                n_q_points_1d,
                const double                                      factor_mass,
                const double                                      factor_laplace,
                const LinearAlgebra::distributed::Vector<double> &src,
                LinearAlgebra::distributed::Vector<double>       &dst)
{
  const FiniteElement<dim>            &fe = dof_handler.get_fe();
  FEValues<dim>                        fe_values(mapping,
                          fe,
                          QGauss<dim>(n_q_points_1d),
                          update_values | update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector     u(0);
  FullMatrix<double>                   cell_matrix(fe.dofs_per_cell);
  Vector<double>                       src_local(fe.dofs_per_cell), dst_local(fe.dofs_per_cell);
  std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
  std::vector<Tensor<1, dim>>          values(fe.dofs_per_cell);
  std::vector<Tensor<2, dim>>          gradients(fe.dofs_per_cell);

  src.update_ghost_values();
  dst = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        cell_matrix = 0;
        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
              {
                values[i]    = fe_values[u].value(i, q);
                gradients[i] = fe_values[u].gradient(i, q);
              }
            for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
              for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
                cell_matrix(i, j) += (factor_mass * (values[i] * values[j]) +
                                      factor_laplace * scalar_product(gradients[i], gradients[j])) *
                                     fe_values.JxW(q);
          }

        cell->get_dof_indices(dof_indices);
        for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
          src_local(i) = src(dof_indices[i]);
        cell_matrix.vmult(dst_local, src_local);
        for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
          dst(dof_indices[i]) += dst_local(i);
      }
  dst.compress(VectorOperation::add);
  src.zero_out_ghost_values();
}



template <int dim>
void
test(const unsigned int degree)
{
  deallog << "dim = " << dim << ", degree = " << degree << std::endl;

  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(tria, 0., 2.);
  tria.refine_global(dim == 2 ? 3 : 1);
  GridTools::transform(&shear<dim>, tria);

  const FE_RaviartThomasNodal<dim> fe(degree);
  DoFHandler<dim>                  dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  deallog << "n_dofs = " << dof_handler.n_dofs() << std::endl;

  const MappingQ<dim> mapping(1);
  const QGauss<1>     quadrature(degree + 2);

  AffineConstraints<double> constraints;
  constraints.close();

  Portable::RT::RaviartThomasOperatorBase<dim, double> rt_operator;
  rt_operator.reinit(mapping, dof_handler, constraints, quadrature);

  const IndexSet locally_relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  LinearAlgebra::distributed::Vector<double> src_host(dof_handler.locally_owned_dofs(),
                                                      locally_relevant,
                                                      MPI_COMM_WORLD);
  LinearAlgebra::distributed::Vector<double> dst_ref(src_host);
  for (const types::global_dof_index i : dof_handler.locally_owned_dofs())
    src_host(i) = std::sin(0.37 * i + 0.1);

  deformed_mesh_test::DeviceVectorType<double> src, dst, dst_ref_device;
  rt_operator.initialize_dof_vector(src);
  rt_operator.initialize_dof_vector(dst);
  rt_operator.initialize_dof_vector(dst_ref_device);

  const auto to_device = [](const LinearAlgebra::distributed::Vector<double> &host,
                            deformed_mesh_test::DeviceVectorType<double>     &device)
  {
    LinearAlgebra::ReadWriteVector<double> rw(host.locally_owned_elements());
    rw.import_elements(host, VectorOperation::insert);
    device.import_elements(rw, VectorOperation::insert);
  };
  to_device(src_host, src);

  const std::array<std::pair<double, double>, 3> factors = {{{1., 0.}, {0., 1.}, {2.5, 0.7}}};
  for (const auto &[factor_mass, factor_laplace] : factors)
    {
      apply_reference(
        mapping, dof_handler, degree + 2, factor_mass, factor_laplace, src_host, dst_ref);
      to_device(dst_ref, dst_ref_device);

      rt_operator.cell_operator_abstracted(dst, src, factor_mass, factor_laplace);

      std::ostringstream name;
      name << "cell_operator_abstracted(" << factor_mass << ", " << factor_laplace << ")";
      deformed_mesh_test::report(name.str(),
                                 deformed_mesh_test::relative_l2_difference(dst, dst_ref_device),
                                 1e-12);
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  for (unsigned int degree = 1; degree <= 4; ++degree)
    test<2>(degree);
  for (unsigned int degree = 1; degree <= 4; ++degree)
    test<3>(degree);
}
