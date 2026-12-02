// Portable::ElasticityOperator with the Ogden material at the stored levels
// of OgdenLinearization beyond grad u and at level 0, nothing stored
// (RecomputedLinearization): vmult_linearized(),
// vmult_linearized_fused() and compute_linearized_diagonal() after
// evaluate_residual_and_linearize(), on the curved, sheared mesh of
// deformed_mesh_util.h. For (alpha1, alpha2) = (2, -2), Mooney-Rivlin,
// against the CPU FEValues reference of elasticity_operator_09; for both
// materials against the level that stores grad u, whose diagonal is checked
// once per mesh against that reference applied to the unit vectors.

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <int dim>
Tensor<2, dim>
mooney_rivlin_linearized(const double          mu1,
                         const double          mu2,
                         const double          kappa,
                         const Tensor<2, dim> &grad_u,
                         const Tensor<2, dim> &grad_du)
{
  Tensor<2, 3> F, G;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      {
        F[i][j] = grad_u[i][j];
        G[i][j] = grad_du[i][j];
      }
  for (unsigned int d = 0; d < 3; ++d)
    F[d][d] += 1.;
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
  const Tensor<2, 3> dP = G * S + F * dS;

  Tensor<2, dim> result;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      result[i][j] = dP[i][j];
  return result;
}



template <int dim, int fe_degree, typename Material>
void
test(const std::string                          &name,
     const int                                   level,
     const Portable::OgdenMaterial<dim, double> &parameters,
     const bool                                  reference_diagonal = false)
{
  using Number     = double;
  using VectorType = DeviceVectorType<Number>;
  using Operator = Portable::ElasticityOperator<dim, fe_degree, Number, Material>;
  using OperatorGradient =
    Portable::ElasticityOperator<dim, fe_degree, Number, Portable::OgdenMaterial<dim, Number>>;

  constexpr double tolerance = 1e-12;

  const Material material = [&]() {
    if constexpr (std::is_constructible_v<Material, const Portable::OgdenMaterial<dim, Number> &>)
      {
        return Material(parameters);
      }
    else
      {
        return Material{
          parameters.mu1, parameters.alpha1, parameters.mu2, parameters.alpha2, parameters.kappa};
      }
  }();
  const bool is_mooney_rivlin = (material.alpha1 == 2. && material.alpha2 == -2.);

  deallog << name << ", dim = " << dim << ", fe_degree = " << fe_degree << ", level " << level
          << ", " << Operator::n_linearization_components
          << " numbers per point" << std::endl;

  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  const CurvedShearedManifold<dim>          manifold;
  make_deformed_triangulation(triangulation, manifold, dim == 2 ? 3 : 1);

  const FESystem<dim> fe(FE_Q<dim>{fe_degree}, dim);
  const MappingQ<dim> mapping(fe_degree);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_owned_dofs    = dof_handler.locally_owned_dofs();
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  AffineConstraints<Number> constraints;
  constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
  VectorTools::interpolate_boundary_values(
    mapping, dof_handler, 0, Functions::ZeroFunction<dim, Number>(dim), constraints);
  constraints.close();

  Operator         op(dof_handler, constraints, material, false);
  OperatorGradient op_gradient(dof_handler, constraints, parameters, false);

  VectorType u, du, residual, dst, dst_ref, diagonal, diagonal_ref;
  for (VectorType *vec : {&u, &du, &residual, &dst, &dst_ref, &diagonal, &diagonal_ref})
    op.initialize_dof_vector(*vec);

  // u small enough for J > 0 at all points (elasticity_operator_09)
  fill_source(u, locally_owned_dofs, &constraints);
  u *= 0.01;
  {
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = constraints.is_constrained(i) ? 0. : std::cos(0.29 * static_cast<double>(i + 2));
    du.import_elements(rw, VectorOperation::insert);
  }

  op.evaluate_residual_and_linearize(residual, u);
  op_gradient.evaluate_residual_and_linearize(dst_ref, u);
  report("evaluate_residual_and_linearize against grad u",
         relative_l2_difference(residual, dst_ref),
         tolerance);

  const auto check = [&](const std::string &name, auto &&apply)
  {
    dst = 0.;
    apply(dst, du);
    Kokkos::fence();
    report(name, relative_l2_difference(dst, dst_ref), tolerance);
  };
  const auto linearized = [&](VectorType &d, const VectorType &s) { op.vmult_linearized(d, s, u); };
  const auto linearized_fused = [&](VectorType &d, const VectorType &s)
  { op.vmult_linearized_fused(d, s, u); };

  if (is_mooney_rivlin)
    {
      reference_hyperelastic_linearized<dim, Number>(
        mapping,
        dof_handler,
        constraints,
        fe_degree + 1,
        [&](const Tensor<2, dim> &grad_u, const Tensor<2, dim> &G) {
          return mooney_rivlin_linearized<dim>(
            material.mu1, material.mu2, material.kappa, grad_u, G);
        },
        locally_owned_dofs,
        locally_relevant_dofs,
        MPI_COMM_WORLD,
        u,
        du,
        dst_ref);
      check("vmult_linearized", linearized);
      check("vmult_linearized_fused", linearized_fused);
    }

  op_gradient.vmult_linearized(dst_ref, du, u);
  check("vmult_linearized against grad u", linearized);
  check("vmult_linearized_fused against grad u", linearized_fused);

  op.compute_linearized_diagonal(diagonal, u);
  op_gradient.compute_linearized_diagonal(diagonal_ref, u);
  report("compute_linearized_diagonal against grad u",
         relative_l2_difference(diagonal, diagonal_ref),
         tolerance);

  // the diagonal of the level that stores grad u: entry i of A e_i
  if (is_mooney_rivlin && reference_diagonal)
    {
      VectorType unit, column;
      op.initialize_dof_vector(unit);
      op.initialize_dof_vector(column);
      LinearAlgebra::ReadWriteVector<Number> rw_diagonal(locally_owned_dofs);
      for (types::global_dof_index i = 0; i < dof_handler.n_dofs(); ++i)
        {
          LinearAlgebra::ReadWriteVector<Number> rw_unit(locally_owned_dofs);
          for (const auto j : locally_owned_dofs)
            rw_unit(j) = (j == i) ? 1. : 0.;
          unit.import_elements(rw_unit, VectorOperation::insert);

          reference_hyperelastic_linearized<dim, Number>(
            mapping,
            dof_handler,
            constraints,
            fe_degree + 1,
            [&](const Tensor<2, dim> &grad_u, const Tensor<2, dim> &G) {
              return mooney_rivlin_linearized<dim>(
                material.mu1, material.mu2, material.kappa, grad_u, G);
            },
            locally_owned_dofs,
            locally_relevant_dofs,
            MPI_COMM_WORLD,
            u,
            unit,
            column);

          // collective
          LinearAlgebra::ReadWriteVector<Number> rw_column(locally_owned_dofs);
          rw_column.import_elements(column, VectorOperation::insert);
          if (locally_owned_dofs.is_element(i))
            rw_diagonal(i) = rw_column(i);
        }
      diagonal.import_elements(rw_diagonal, VectorOperation::insert);
      report("compute_linearized_diagonal of grad u against FEValues",
             relative_l2_difference(diagonal_ref, diagonal),
             tolerance);
    }
}



template <int dim, Portable::OgdenLinearization level>
using Ogden = Portable::OgdenMaterial<dim, double, Portable::EigenSolver::closed_form, level>;

template <int dim, int fe_degree>
void
test()
{
  using L = Portable::OgdenLinearization;
  for (const auto &[name, parameters] :
       {std::pair<std::string, Portable::OgdenMaterial<dim, double>>{"Mooney-Rivlin",
                                                                     {0.8, 2., -0.3, -2., 2.5}},
        std::pair<std::string, Portable::OgdenMaterial<dim, double>>{"Ogden",
                                                                     {0.9, 3.7, -0.2, -1.3, 2.5}}})
    {
      test<dim,
           fe_degree,
           Portable::RecomputedLinearization<dim, double, Portable::OgdenMaterial<dim, double>>>(
        name, 0, parameters, true);
      test<dim, fe_degree, Ogden<dim, L::eigenvectors>>(name, 2, parameters);
      test<dim, fe_degree, Ogden<dim, L::stretches>>(name, 3, parameters);
      test<dim, fe_degree, Ogden<dim, L::stress_coefficients>>(name, 4, parameters);
      test<dim, fe_degree, Ogden<dim, L::folded>>(name, 5, parameters);
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 2>();
  test<3, 1>();
  test<3, 2>();
}
