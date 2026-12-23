// Portable::TetElasticityOperator with periodicity in all directions, the
// vertex at the centre fixed and some masters and other DoFs prescribed, and
// with the macroscopic gradient H of AffineGradientMaterial, set after the
// first evaluation: residual, linearized operator, diagonal and stress
// integrals against an FEValues loop between AffineConstraints::distribute()
// and condense() with the material at grad w + H. The vectors are large at
// the slaves, which nothing may read; constrained rows dst[c] = src[c].

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <array>
#include <string>

#include "../tests.h"

#include "operators/portable_tet_elasticity_operator.h"
#include "periodic_tet_util.h"

using namespace dealii;
using namespace periodic_tet_test;

using Svk   = Portable::SaintVenantKirchhoffMaterial<dim, double>;
using Ogden = Portable::OgdenMaterial<dim,
                                      double,
                                      Portable::EigenSolver::closed_form,
                                      Portable::OgdenLinearization::folded>;

template <typename Material>
using Affine = Portable::AffineGradientMaterial<dim, double, Material>;

using DeviceVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Default>;



// Material: that of the operator, reference: without H
template <int degree, typename Material, typename Reference>
void
test(const std::string &name, const Material &material, const Reference &reference)
{
  parallel::fullydistributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  create_box(tria, 4);

  const FESystem<dim> fe(FE_SimplexP<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const IndexSet     owned = dof_handler.locally_owned_dofs();
  const unsigned int n     = dof_handler.n_dofs();

  AffineConstraints<double> constraints;
  IndexSet                  prescribed;
  make_constraints(dof_handler, 11, constraints, prescribed);
  const auto     all_constraints = deformed_mesh_test::gather_constraints(constraints, owned);
  const IndexSet all_prescribed  = gather_index_set(prescribed, owned);
  unsigned int   n_slaves        = 0;
  for (const auto &line : all_constraints.get_lines())
    n_slaves += !line.entries.empty();

  using Operator = Portable::TetElasticityOperator<degree, double, Material>;
  Operator op(dof_handler, constraints, material, prescribed);
  deallog << name << ", degree = " << degree << ", cells = " << tria.n_global_active_cells()
          << ", dofs = " << n << ", slaves = " << n_slaves
          << ", constrained = " << all_constraints.n_constraints()
          << ", prescribed = " << all_prescribed.n_elements() << std::endl;

  Tensor<2, dim> H;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      H[i][j] = (i == j) ? 0.1 / (1. + i) : 0.02 * (1. + i - 2. * j);

  Vector<double> w(n), s(n);
  for (unsigned int i = 0; i < n; ++i)
    {
      const bool constrained = all_constraints.is_constrained(i);
      w[i]                   = (constrained ? 3. : 0.004 / degree) * std::sin(1.3 * i);
      s[i]                   = (constrained ? 5. : 1.) * std::cos(0.7 * i);
    }
  DeviceVector w_device, s_device, result;
  for (DeviceVector *v : {&w_device, &s_device, &result})
    op.initialize_dof_vector(*v);
  to_device(w_device, w, owned);
  to_device(s_device, s, owned);

  // the values the operator uses
  Vector<double> w_all(w), s_all(s);
  all_constraints.distribute(w_all);
  for (const auto i : all_prescribed)
    s_all[i] = 0.;
  all_constraints.distribute(s_all);

  Vector<double>           residual(n), tangent(n), diagonal(n);
  std::array<double, 11>   sums{};
  const MappingFE<dim>     mapping(FE_SimplexP<dim>{1});
  const QGaussSimplex<dim> quadrature(degree + 1);
  FEValues<dim>            fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  std::vector<Tensor<2, dim>>          grad_w(quadrature.size()), grad_s(quadrature.size());
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  const FEValuesExtractors::Vector     displacement(0);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        cell->get_dof_indices(indices);
        fe_values[displacement].get_function_gradients(w_all, grad_w);
        fe_values[displacement].get_function_gradients(s_all, grad_s);
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            const double         JxW  = fe_values.JxW(q);
            const Tensor<2, dim> grad = grad_w[q] + H;
            const Tensor<2, dim> P    = reference.stress(grad);
            const Tensor<2, dim> dP   = reference.linearized_stress(grad, grad_s[q]);
            for (unsigned int i = 0; i < indices.size(); ++i)
              {
                const Tensor<2, dim> grad_i = fe_values[displacement].gradient(i, q);
                residual[indices[i]] += scalar_product(P, grad_i) * JxW;
                tangent[indices[i]] += scalar_product(dP, grad_i) * JxW;
                // no cell has a slave and its master
                diagonal[indices[i]] +=
                  scalar_product(reference.linearized_stress(grad, grad_i), grad_i) * JxW;
              }
            for (unsigned int i = 0; i < dim; ++i)
              for (unsigned int j = 0; j < dim; ++j)
                sums[dim * i + j] += P[i][j] * JxW;
            sums[9] += JxW;
            sums[10] += determinant(grad + unit_symmetric_tensor<dim>()) * JxW;
          }
      }
  for (Vector<double> *v : {&residual, &tangent, &diagonal})
    {
      Utilities::MPI::sum(*v, MPI_COMM_WORLD, *v);
      all_constraints.condense(*v);
    }
  for (double &value : sums)
    value = Utilities::MPI::sum(value, MPI_COMM_WORLD);
  for (unsigned int i = 0; i < n; ++i)
    if (all_constraints.is_constrained(i) || all_prescribed.is_element(i))
      {
        residual[i] = all_prescribed.is_element(i) ? 0. : w[i];
        tangent[i]  = s[i];
        diagonal[i] = 1.;
      }

  // Ogden: exponent 16.7
  const double tolerance = (name.find("ogden") == 0) ? 1e-10 : 1e-12;
  const auto   compare   = [&](const std::string &what, const Vector<double> &expected)
  {
    // rows without and with a constraint apart: the sizes differ
    const Vector<double>  computed = to_host(result, owned);
    std::array<double, 2> error{}, norm{};
    for (unsigned int i = 0; i < n; ++i)
      {
        const bool fixed = all_constraints.is_constrained(i) || all_prescribed.is_element(i);
        error[fixed]     = std::max(error[fixed], std::abs(computed[i] - expected[i]));
        norm[fixed]      = std::max(norm[fixed], std::abs(expected[i]));
      }
    if (norm[0] > 0. && error[0] < tolerance * norm[0] && error[1] == 0.)
      deallog << what << " OK" << std::endl;
    else
      deallog << what << " relative error " << error[0] / norm[0] << ", fixed rows " << error[1]
              << std::endl;
  };

  // sets up all kernels, with H = 0
  op.evaluate_residual_and_linearize(result, w_device);
  op.set_macroscopic_gradient(H);

  op.evaluate_residual(result, w_device);
  compare("residual", residual);
  result = 0.;
  op.evaluate_residual_and_linearize(result, w_device);
  compare("residual and linearize", residual);
  op.vmult_linearized(result, s_device, w_device);
  compare("linearized", tangent);
  op.compute_linearized_diagonal(result, w_device);
  compare("diagonal", diagonal);

  const auto computed_sums = op.integrate_stress(w_device);
  double     error = 0., norm = 0.;
  for (unsigned int i = 0; i < 11; ++i)
    {
      error = std::max(error, std::abs(computed_sums[i] - sums[i]));
      norm  = std::max(norm, std::abs(sums[i]));
    }
  if (error < tolerance * norm)
    deallog << "stress integrals OK" << std::endl;
  else
    deallog << "stress integrals relative error " << error / norm << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  const Svk            svk{1.7, 0.6};
  const Ogden          ogden{6.24, 16.714, 935., 4.456, 2.1e4};
  const Tensor<2, dim> zero;
  const Affine<Svk>    affine_svk(svk, zero);
  const Affine<Ogden>  affine_ogden(ogden, zero);
  // level 0: grad w recomputed from w
  const Portable::RecomputedLinearization<dim, double, Affine<Svk>> affine_svk0{affine_svk};

  test<1>("svk", affine_svk, svk);
  test<2>("svk", affine_svk, svk);
  test<3>("svk", affine_svk, svk);
  test<2>("svk level 0", affine_svk0, svk);
  test<1>("ogden folded", affine_ogden, ogden);
  test<2>("ogden folded", affine_ogden, ogden);
  test<3>("ogden folded", affine_ogden, ogden);
}
