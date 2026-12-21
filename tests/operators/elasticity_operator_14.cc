// Portable::ElasticityOperator with periodicity constraints on a box whose
// vertices are moved by a displacement of period 1 in every coordinate (opposite faces
// stay translates of each other), periodic in all directions, with the
// centre vertex pinned. Linear elasticity (all vmult variants and the
// diagonal) and the Saint Venant-Kirchhoff residual and its linearization
// against P^T A P x: the CPU FEValues reference of deformed_mesh_util.h
// without constraints between AffineConstraints::distribute() and
// AffineConstraints::condense() on the host; constrained rows dst[c] = src[c].
// Degree 3 with rotated and mirrored periodic faces.

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/vector.h>

#include "../tests.h"

#include "base/periodicity_constraints.h"
#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <typename Number>
Vector<double>
to_host(const DeviceVectorType<Number> &vec, const IndexSet &owned)
{
  LinearAlgebra::ReadWriteVector<Number> rw(owned);
  rw.import_elements(vec, VectorOperation::insert);
  Vector<double> host(owned.size());
  for (const auto i : owned)
    host[i] = rw(i);
  Utilities::MPI::sum(host, MPI_COMM_WORLD, host);
  return host;
}



template <typename Number>
void
to_device(const Vector<double> &host, const IndexSet &owned, DeviceVectorType<Number> &vec)
{
  LinearAlgebra::ReadWriteVector<Number> rw(owned);
  for (const auto i : owned)
    rw(i) = static_cast<Number>(host[i]);
  vec.import_elements(rw, VectorOperation::insert);
}



template <int dim, int fe_degree, int n_q_points_1d = fe_degree + 1>
void
test(const bool rotated = false)
{
  using Number      = double;
  using VectorType  = DeviceVectorType<Number>;
  using Linear      = Portable::LinearElasticMaterial<dim, Number>;
  using SVK         = Portable::SaintVenantKirchhoffMaterial<dim, Number>;
  using Operator    = Portable::ElasticityOperator<dim, fe_degree, Number, Linear, n_q_points_1d>;
  using OperatorSVK = Portable::ElasticityOperator<dim, fe_degree, Number, SVK, n_q_points_1d>;

  constexpr double tolerance = 1e-12;
  const double     lambda = 1.7, mu = 0.6;

  deallog << "dim = " << dim << ", fe_degree = " << fe_degree
          << ", n_q_points_1d = " << n_q_points_1d << (rotated ? ", rotated cells" : "")
          << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  if constexpr (dim == 3)
    if (rotated)
      make_rotated_slabs(triangulation, 4, 18);
  if (!rotated)
    GridGenerator::subdivided_hyper_cube(triangulation, 4, 0., 1., true);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> q = p;
      for (unsigned int d = 0; d < dim; ++d)
        {
          double s = 0.05;
          for (unsigned int e = 0; e < dim; ++e)
            if (e != d)
              s *= std::sin(2. * numbers::PI * p[e]);
          q[d] += s;
        }
      return q;
    },
    triangulation);
  add_periodicity(triangulation);

  const FESystem<dim> fe(FE_Q<dim>{fe_degree}, dim);
  const MappingQ<dim> mapping(fe_degree);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  const IndexSet owned    = dof_handler.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);

  // the pinned centre vertex (it does not move), then the periodicity
  AffineConstraints<Number> constraints(owned, relevant);
  Point<dim>                centre;
  for (unsigned int d = 0; d < dim; ++d)
    centre[d] = 0.5;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial())
      for (const unsigned int v : cell->vertex_indices())
        if (cell->vertex(v).distance(centre) < 1e-12)
          for (unsigned int c = 0; c < dim; ++c)
            if (!constraints.is_constrained(cell->vertex_dof_index(v, c)))
              constraints.add_line(cell->vertex_dof_index(v, c));
  AffineConstraints<Number> periodicity(owned, relevant);
  Portable::make_periodicity_constraints(dof_handler, periodicity);
  periodicity.close();
  constraints.merge(periodicity);
  constraints.close();

  AffineConstraints<Number> none(owned, relevant);
  none.close();

  // for the reference: complete on every rank
  const AffineConstraints<double> all_constraints = gather_constraints(constraints, owned);

  deallog << "n_dofs = " << dof_handler.n_dofs()
          << ", periodic slaves = " << gather_constraints(periodicity, owned).n_constraints()
          << ", constrained = " << all_constraints.n_constraints() << std::endl;

  Operator op(dof_handler, constraints, Linear{lambda, mu}, false);
  // ignored on several ranks; on one rank deal.II may not allow it
  Operator    op_overlap(dof_handler,
                      constraints,
                      Linear{lambda, mu},
                      Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) > 1);
  OperatorSVK op_svk(dof_handler, constraints, SVK{lambda, mu}, false);

  VectorType src, du, dst, full, ref, diag_full, diag_ref;
  for (VectorType *vec : {&src, &du, &dst, &full, &ref, &diag_full, &diag_ref})
    op.initialize_dof_vector(*vec);
  fill_source(src, owned, &constraints);
  {
    LinearAlgebra::ReadWriteVector<Number> rw(owned);
    for (const auto i : owned)
      rw(i) = constraints.is_constrained(i) ? 0. : std::cos(0.29 * static_cast<double>(i + 2));
    du.import_elements(rw, VectorOperation::insert);
  }

  // P x on the host: the slaves take the values of their masters
  const auto expand = [&](const VectorType &x)
  {
    Vector<double> host = to_host(x, owned);
    all_constraints.distribute(host);
    VectorType expanded;
    op.initialize_dof_vector(expanded);
    to_device(host, owned, expanded);
    return expanded;
  };
  // P^T y, constrained rows = x
  const auto condense = [&](const VectorType &y, const VectorType &x, VectorType &result)
  {
    Vector<double>       host   = to_host(y, owned);
    const Vector<double> x_host = to_host(x, owned);
    all_constraints.condense(host);
    for (const auto i : owned)
      if (constraints.is_constrained(i))
        host[i] = x_host[i];
    to_device(host, owned, result);
  };

  const auto check = [&](const std::string &name, auto &&apply, const VectorType &x)
  {
    dst = 0.;
    apply(dst, x);
    Kokkos::fence();
    report(name, relative_l2_difference(dst, ref), tolerance);
  };

  // linear elasticity
  reference_elasticity<dim, Number>(mapping,
                                    dof_handler,
                                    none,
                                    n_q_points_1d,
                                    lambda,
                                    mu,
                                    owned,
                                    relevant,
                                    MPI_COMM_WORLD,
                                    expand(src),
                                    full,
                                    diag_full);
  condense(full, src, ref);

  check(
    "vmult", [&](VectorType &d, const VectorType &s) { op.vmult(d, s); }, src);
  check(
    "Tvmult", [&](VectorType &d, const VectorType &s) { op.Tvmult(d, s); }, src);
  check(
    "vmult_batched", [&](VectorType &d, const VectorType &s) { op.vmult_batched(d, s); }, src);
  check(
    "vmult_fused", [&](VectorType &d, const VectorType &s) { op.vmult_fused(d, s); }, src);
  check(
    "vmult_batched, overlap requested",
    [&](VectorType &d, const VectorType &s)
    {
      VectorType d_overlap, s_overlap;
      op_overlap.initialize_dof_vector(d_overlap);
      op_overlap.initialize_dof_vector(s_overlap);
      s_overlap.copy_locally_owned_data_from(s);
      op_overlap.vmult_batched(d_overlap, s_overlap);
      d.copy_locally_owned_data_from(d_overlap);
    },
    src);
  if constexpr (dim == 3)
    {
      check(
        "vmult_benchmark",
        [&](VectorType &d, const VectorType &s) { op.vmult_benchmark(d, s); },
        src);
      check(
        "vmult_bk3", [&](VectorType &d, const VectorType &s) { op.vmult_bk3(d, s); }, src);
      check(
        "vmult_portable",
        [&](VectorType &d, const VectorType &s) { op.vmult_portable(d, s); },
        src);
    }

  // diag(P^T A P): no cell holds two DoFs of one periodic class, so the
  // diagonals of a class add up
  {
    VectorType ones;
    op.initialize_dof_vector(ones);
    ones = 1.;
    condense(diag_full, ones, diag_ref);
    op.compute_diagonal();
    Kokkos::fence();
    report("compute_diagonal",
           max_relative_diagonal_error(
             op.get_matrix_diagonal_inverse()->get_vector(), diag_ref, owned, MPI_COMM_WORLD),
           tolerance);
  }

  // Saint Venant-Kirchhoff at u = 0.05 src
  VectorType u(src);
  u *= 0.05;
  reference_svk_residual<dim, Number>(mapping,
                                      dof_handler,
                                      none,
                                      n_q_points_1d,
                                      lambda,
                                      mu,
                                      owned,
                                      relevant,
                                      MPI_COMM_WORLD,
                                      expand(u),
                                      full);
  condense(full, u, ref);
  check(
    "evaluate_residual",
    [&](VectorType &d, const VectorType &s) { op_svk.evaluate_residual(d, s); },
    u);
  check(
    "evaluate_residual_and_linearize_fused",
    [&](VectorType &d, const VectorType &s) { op_svk.evaluate_residual_and_linearize_fused(d, s); },
    u);

  reference_svk_linearized<dim, Number>(mapping,
                                        dof_handler,
                                        none,
                                        n_q_points_1d,
                                        lambda,
                                        mu,
                                        owned,
                                        relevant,
                                        MPI_COMM_WORLD,
                                        expand(u),
                                        expand(du),
                                        full);
  condense(full, du, ref);
  check(
    "vmult_linearized",
    [&](VectorType &d, const VectorType &s) { op_svk.vmult_linearized(d, s, u); },
    du);
  check(
    "vmult_linearized_fused",
    [&](VectorType &d, const VectorType &s) { op_svk.vmult_linearized_fused(d, s, u); },
    du);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1>();
  test<2, 2>();
  test<3, 1>();
  test<3, 2>();
  test<3, 3>(true);
}
