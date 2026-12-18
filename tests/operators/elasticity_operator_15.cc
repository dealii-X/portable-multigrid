// Portable::AffineGradientMaterial: the operators of u = H X + w for a
// constant, non-symmetric H, acting on the periodic w (the periodic box of
// elasticity_operator_14). Saint Venant-Kirchhoff and Ogden with
// (alpha1, alpha2) = (2, -2) (Mooney-Rivlin, closed form of
// elasticity_operator_09): the residual, the linearized operator (stored,
// fused, recomputed) and its diagonal against the CPU FEValues reference
// with P(grad w + H) between AffineConstraints::distribute() and condense();
// vmult*() (the residual) and integrate_stress(), with the volume of F =
// I + H + grad w. The operators are set up with another H, replaced by
// set_macroscopic_gradient().

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/vector.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <int dim>
Tensor<2, 3>
deformation_3d(const Tensor<2, dim> &grad_u)
{
  Tensor<2, 3> F;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      F[i][j] = grad_u[i][j];
  for (unsigned int d = 0; d < 3; ++d)
    F[d][d] += 1.;
  return F;
}

template <int dim>
Tensor<2, dim> restrict(const Tensor<2, 3> &T)
{
  Tensor<2, dim> result;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      result[i][j] = T[i][j];
  return result;
}

// P = F S, S = lambda tr(E) I + 2 mu E, E = (F^T F - I) / 2
template <int dim>
Tensor<2, dim>
svk(const double lambda, const double mu, const Tensor<2, dim> &grad_u)
{
  const Tensor<2, dim> F = restrict<dim>(deformation_3d<dim>(grad_u));
  const Tensor<2, dim> I = unit_symmetric_tensor<dim>();
  const Tensor<2, dim> E = 0.5 * (transpose(F) * F - I);
  return F * (lambda * trace(E) * I + 2. * mu * E);
}

template <int dim>
Tensor<2, dim>
svk_linearized(const double          lambda,
               const double          mu,
               const Tensor<2, dim> &grad_u,
               const Tensor<2, dim> &G)
{
  const Tensor<2, dim> F  = restrict<dim>(deformation_3d<dim>(grad_u));
  const Tensor<2, dim> I  = unit_symmetric_tensor<dim>();
  const Tensor<2, dim> E  = 0.5 * (transpose(F) * F - I);
  const Tensor<2, dim> dE = 0.5 * (transpose(F) * G + transpose(G) * F);
  return G * (lambda * trace(E) * I + 2. * mu * E) + F * (lambda * trace(dE) * I + 2. * mu * dE);
}

// Mooney-Rivlin in invariants of C (2D: plane strain, C_33 = 1)
template <int dim>
Tensor<2, dim>
mooney_rivlin(const double mu1, const double mu2, const double kappa, const Tensor<2, dim> &grad_u)
{
  const Tensor<2, 3> F     = deformation_3d<dim>(grad_u);
  const Tensor<2, 3> I     = unit_symmetric_tensor<3>();
  const Tensor<2, 3> C     = transpose(F) * F;
  const Tensor<2, 3> C_inv = invert(C);
  const double       J     = determinant(F);
  const double       I1    = trace(C);
  const double       I2    = 0.5 * (I1 * I1 - trace(C * C));
  const Tensor<2, 3> S     = mu1 * std::pow(J, -2. / 3.) * (I - I1 / 3. * C_inv) -
                         mu2 * std::pow(J, -4. / 3.) * (I1 * I - C - 2. / 3. * I2 * C_inv) +
                         0.5 * kappa * (J * J - 1.) * C_inv;
  return restrict<dim>(F * S);
}

template <int dim>
Tensor<2, dim>
mooney_rivlin_linearized(const double          mu1,
                         const double          mu2,
                         const double          kappa,
                         const Tensor<2, dim> &grad_u,
                         const Tensor<2, dim> &grad_du)
{
  const Tensor<2, 3> F = deformation_3d<dim>(grad_u);
  Tensor<2, 3>       G;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      G[i][j] = grad_du[i][j];
  const Tensor<2, 3> I     = unit_symmetric_tensor<3>();
  const Tensor<2, 3> C     = transpose(F) * F;
  const Tensor<2, 3> C_inv = invert(C);
  const double       J     = determinant(F);
  const double       I1    = trace(C);
  const double       I2    = 0.5 * (I1 * I1 - trace(C * C));
  const double       J23 = std::pow(J, -2. / 3.), J43 = std::pow(J, -4. / 3.);

  const Tensor<2, 3> A1 = I - I1 / 3. * C_inv;
  const Tensor<2, 3> A2 = I1 * I - C - 2. / 3. * I2 * C_inv;
  const Tensor<2, 3> S  = mu1 * J23 * A1 - mu2 * J43 * A2 + 0.5 * kappa * (J * J - 1.) * C_inv;

  const Tensor<2, 3> dC        = transpose(F) * G + transpose(G) * F;
  const double       dJ_over_J = 0.5 * scalar_product(C_inv, dC);
  const double       dI1       = trace(dC);
  const double       dI2       = I1 * dI1 - scalar_product(C, dC);
  const Tensor<2, 3> dC_inv    = -C_inv * dC * C_inv;
  const Tensor<2, 3> dS =
    mu1 * J23 * (-2. / 3. * dJ_over_J * A1 - dI1 / 3. * C_inv - I1 / 3. * dC_inv) -
    mu2 * J43 * (-4. / 3. * dJ_over_J * A2 + dI1 * I - dC - 2. / 3. * (dI2 * C_inv + I2 * dC_inv)) +
    kappa * J * J * dJ_over_J * C_inv + 0.5 * kappa * (J * J - 1.) * dC_inv;
  return restrict<dim>(G * S + F * dS);
}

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



// Base: the material without H; stress / linearized: the reference of the
// base material at grad u
template <int dim, int fe_degree, typename Base, typename Stress, typename Linearized>
void
test(const std::string &name,
     const Base        &base,
     const Stress      &stress,
     const Linearized  &linearized,
     const bool         check_diagonal)
{
  constexpr int n_q_points_1d = fe_degree + 1;
  using Number                = double;
  using VectorType            = DeviceVectorType<Number>;
  using Material              = Portable::AffineGradientMaterial<dim, Number, Base>;
  using Recomputed            = Portable::RecomputedLinearization<dim, Number, Material>;
  using Operator = Portable::ElasticityOperator<dim, fe_degree, Number, Material, n_q_points_1d>;
  using OperatorR0 =
    Portable::ElasticityOperator<dim, fe_degree, Number, Recomputed, n_q_points_1d>;

  constexpr double tolerance = 1e-12;

  deallog << name << ", dim = " << dim << ", fe_degree = " << fe_degree << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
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
  for (unsigned int d = 0; d < dim; ++d)
    DoFTools::make_periodicity_constraints(dof_handler, 2 * d, 2 * d + 1, d, periodicity);
  periodicity.close();
  constraints.merge(periodicity);
  constraints.close();

  AffineConstraints<Number> none(owned, relevant);
  none.close();

  // for the reference: complete on every rank
  const AffineConstraints<double> all_constraints = gather_constraints(constraints, owned);

  // non-symmetric, J > 0 with the w below
  Tensor<2, dim> H;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      H[i][j] = (i == j) ? 0.08 - 0.05 * i : 0.03 * (i + 1) - 0.02 * j;

  const Material material(base, -2. * H);
  Operator       op(dof_handler, constraints, material, false);
  OperatorR0     op_recomputed(dof_handler, constraints, Recomputed(material), false);
  op.set_macroscopic_gradient(H);
  op_recomputed.set_macroscopic_gradient(H);

  VectorType w, dw, dst, full, ref;
  for (VectorType *vec : {&w, &dw, &dst, &full, &ref})
    op.initialize_dof_vector(*vec);
  fill_source(w, owned, &constraints);
  w *= 0.01;
  {
    LinearAlgebra::ReadWriteVector<Number> rw(owned);
    for (const auto i : owned)
      rw(i) = constraints.is_constrained(i) ? 0. : std::cos(0.29 * static_cast<double>(i + 2));
    dw.import_elements(rw, VectorOperation::insert);
  }

  const auto expand = [&](const VectorType &x)
  {
    Vector<double> host = to_host(x, owned);
    all_constraints.distribute(host);
    VectorType expanded;
    op.initialize_dof_vector(expanded);
    to_device(host, owned, expanded);
    return expanded;
  };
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
  const auto check = [&](const std::string &label, auto &&apply, const VectorType &x)
  {
    dst = 0.;
    apply(dst, x);
    Kokkos::fence();
    report(label, relative_l2_difference(dst, ref), tolerance);
  };

  const VectorType w_full               = expand(w);
  const auto       reference_linearized = [&](const VectorType &direction, VectorType &result)
  {
    reference_hyperelastic_linearized<dim, Number>(
      mapping,
      dof_handler,
      none,
      n_q_points_1d,
      [&](const Tensor<2, dim> &grad_w, const Tensor<2, dim> &G)
      { return linearized(grad_w + H, G); },
      owned,
      relevant,
      MPI_COMM_WORLD,
      w_full,
      expand(direction),
      full);
    condense(full, direction, result);
  };

  // R(w)
  reference_hyperelastic_residual<dim, Number>(
    mapping,
    dof_handler,
    none,
    n_q_points_1d,
    [&](const Tensor<2, dim> &grad_w) { return stress(grad_w + H); },
    owned,
    relevant,
    MPI_COMM_WORLD,
    w_full,
    full);
  condense(full, w, ref);
  check(
    "evaluate_residual",
    [&](VectorType &d, const VectorType &s) { op.evaluate_residual(d, s); },
    w);
  check(
    "evaluate_residual_fused",
    [&](VectorType &d, const VectorType &s) { op.evaluate_residual_fused(d, s); },
    w);
  check(
    "evaluate_residual_and_linearize",
    [&](VectorType &d, const VectorType &s) { op.evaluate_residual_and_linearize(d, s); },
    w);
  check(
    "evaluate_residual_and_linearize_fused",
    [&](VectorType &d, const VectorType &s) { op.evaluate_residual_and_linearize_fused(d, s); },
    w);

  check(
    "vmult_batched", [&](VectorType &d, const VectorType &s) { op.vmult_batched(d, s); }, w);
  check(
    "vmult_fused", [&](VectorType &d, const VectorType &s) { op.vmult_fused(d, s); }, w);
  if constexpr (dim == 3)
    {
      check(
        "vmult_benchmark",
        [&](VectorType &d, const VectorType &s) { op.vmult_benchmark(d, s); },
        w);
      check(
        "vmult_bk3", [&](VectorType &d, const VectorType &s) { op.vmult_bk3(d, s); }, w);
      check(
        "vmult_portable", [&](VectorType &d, const VectorType &s) { op.vmult_portable(d, s); }, w);
    }

  // the integrals of P, 1 and det(F)
  {
    const Vector<double> w_host = to_host(w_full, owned);
    const QGauss<dim>    quadrature(n_q_points_1d);
    FEValues<dim>        fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
    const FEValuesExtractors::Vector displacement(0);
    std::vector<Tensor<2, dim>>      grad_w(quadrature.size());
    Vector<double>                   sums(dim * dim + 2);
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(w_host, grad_w);
        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            const Tensor<2, dim> P = stress(grad_w[q] + H);
            for (unsigned int i = 0; i < dim; ++i)
              for (unsigned int j = 0; j < dim; ++j)
                sums[i * dim + j] += P[i][j] * fe_values.JxW(q);
            sums[dim * dim] += fe_values.JxW(q);
            sums[dim * dim + 1] +=
              determinant(deformation_3d<dim>(grad_w[q] + H)) * fe_values.JxW(q);
          }
      }
    Utilities::MPI::sum(sums, MPI_COMM_WORLD, sums);
    const auto result  = op.integrate_stress(w);
    double     error_p = 0., norm_p = 0.;
    for (unsigned int k = 0; k < dim * dim; ++k)
      {
        error_p += (result[k] - sums[k]) * (result[k] - sums[k]);
        norm_p += sums[k] * sums[k];
      }
    report("integrate_stress, P", std::sqrt(error_p / norm_p), tolerance);
    report("integrate_stress, volumes",
           std::max(std::abs(result[dim * dim] - sums[dim * dim]),
                    std::abs(result[dim * dim + 1] - sums[dim * dim + 1])),
           tolerance);
  }

  // the operator linearized at w
  reference_linearized(dw, ref);
  check(
    "vmult_linearized",
    [&](VectorType &d, const VectorType &s) { op.vmult_linearized(d, s, w); },
    dw);
  check(
    "vmult_linearized_fused",
    [&](VectorType &d, const VectorType &s) { op.vmult_linearized_fused(d, s, w); },
    dw);
  check(
    "vmult_linearized, nothing stored",
    [&](VectorType &d, const VectorType &s) { op_recomputed.vmult_linearized(d, s, w); },
    dw);

  // its diagonal, column by column of the reference
  if (check_diagonal)
    {
      LinearAlgebra::ReadWriteVector<Number> rw_diagonal(owned);
      VectorType                             unit, column;
      op.initialize_dof_vector(unit);
      op.initialize_dof_vector(column);
      for (types::global_dof_index i = 0; i < dof_handler.n_dofs(); ++i)
        {
          LinearAlgebra::ReadWriteVector<Number> rw_unit(owned);
          for (const auto j : owned)
            rw_unit(j) = (j == i) ? 1. : 0.;
          unit.import_elements(rw_unit, VectorOperation::insert);
          reference_linearized(unit, column);
          LinearAlgebra::ReadWriteVector<Number> rw_column(owned);
          rw_column.import_elements(column, VectorOperation::insert);
          if (owned.is_element(i))
            rw_diagonal(i) = rw_column(i);
        }
      ref.import_elements(rw_diagonal, VectorOperation::insert);
      check(
        "compute_linearized_diagonal",
        [&](VectorType &d, const VectorType &s) { op.compute_linearized_diagonal(d, s); },
        w);
      check(
        "compute_linearized_diagonal, nothing stored",
        [&](VectorType &d, const VectorType &s)
        { op_recomputed.compute_linearized_diagonal(d, s); },
        w);
    }
}



template <int dim, int fe_degree>
void
test_both(const bool check_diagonal)
{
  const double lambda = 1.7, mu = 0.6;
  test<dim, fe_degree>(
    "SVK",
    Portable::SaintVenantKirchhoffMaterial<dim, double>{lambda, mu},
    [&](const Tensor<2, dim> &g) { return svk<dim>(lambda, mu, g); },
    [&](const Tensor<2, dim> &g, const Tensor<2, dim> &G)
    { return svk_linearized<dim>(lambda, mu, g, G); },
    check_diagonal);

  const Portable::OgdenMaterial<dim, double> ogden{0.8, 2., -0.3, -2., 2.5};
  test<dim, fe_degree>(
    "Ogden (Mooney-Rivlin)",
    ogden,
    [&](const Tensor<2, dim> &g)
    { return mooney_rivlin<dim>(ogden.mu1, ogden.mu2, ogden.kappa, g); },
    [&](const Tensor<2, dim> &g, const Tensor<2, dim> &G)
    { return mooney_rivlin_linearized<dim>(ogden.mu1, ogden.mu2, ogden.kappa, g, G); },
    check_diagonal);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test_both<2, 1>(true);
  test_both<2, 2>(true);
  test_both<3, 1>(true);
  test_both<3, 2>(false);
}
