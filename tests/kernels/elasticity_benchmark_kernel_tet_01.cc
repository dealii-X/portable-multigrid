// Benchmark::LinearElasticityTetKernel
// (kernels/elasticity_benchmark_kernel_tet.h) against the element matrices
//   lambda (div v, div u) + 2 mu (eps(v), eps(u))
// of FESystem(FE_SimplexP(degree), 3) assembled with FEValues on curved
// tetrahedra (quadratic mapping), for element-local vectors u: the
// benchmark's quadrature (14, 35, 59 points for degree 1, 2, 3), other
// numbers of points, and teams of 64 threads. The last batch is not full,
// and with two teams a team goes through several batches.

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <Kokkos_Core.hpp>

#include <random>

#include "../tests.h"

#include "kernels/elasticity_benchmark_kernel_tet.h"

using namespace dealii;

constexpr double lambda = 1.7;
constexpr double mu     = 0.6;

// x -> (x, y + 0.2 x^2, z + 0.1 x y + 0.15 y^2) and its inverse
template <bool inverse>
class Deformation : public Function<3>
{
public:
  Deformation()
    : Function<3>(3)
  {}

  void
  vector_value(const Point<3> &p, Vector<double> &values) const override
  {
    const double sign = inverse ? -1. : 1.;
    values(0)         = p[0];
    values(1)         = p[1] + sign * 0.2 * p[0] * p[0];
    const double y    = inverse ? values(1) : p[1];
    values(2)         = p[2] + sign * (0.1 * p[0] * y + 0.15 * y * y);
  }
};



template <unsigned int degree, unsigned int nq, unsigned int blockSize>
void
test(const Quadrature<3> &quadrature, const unsigned int n_teams)
{
  constexpr unsigned int dim = 3;
  constexpr unsigned int nm  = (degree + 1) * (degree + 2) * (degree + 3) / 6;
  using Kernel               = Benchmark::
    LinearElasticityTetKernel<double, nm, nq, Benchmark::LinearElasticStress<double>, blockSize>;

  deallog << "degree = " << degree << ", n_q_points = " << nq << ", block size = " << blockSize
          << ", elements per batch = " << Kernel::nelmtPerBatch << ", teams = " << n_teams
          << std::endl;
  AssertThrow(quadrature.size() == nq, ExcInternalError());

  const Deformation<false>    push_forward;
  const Deformation<true>     pull_back;
  const FunctionManifold<dim> manifold(push_forward, pull_back);
  Triangulation<dim>          tria;
  GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2);
  GridTools::transform(
    [&](const Point<dim> &p)
    {
      Vector<double> values(dim);
      push_forward.vector_value(p, values);
      return Point<dim>(values(0), values(1), values(2));
    },
    tria);
  tria.set_all_manifold_ids(0);
  tria.set_manifold(0, manifold);

  const FE_SimplexP<dim> fe_p(degree);
  const FESystem<dim>    fe(fe_p, dim);
  const MappingFE<dim>   mapping(FE_SimplexP<dim>(2));
  FEValues<dim>          fe_values(mapping,
                          fe,
                          quadrature,
                          update_gradients | update_JxW_values | update_inverse_jacobians);
  const unsigned int     n_cells = tria.n_active_cells();
  const unsigned int     n_dofs  = fe.n_dofs_per_cell();
  AssertThrow(fe_p.n_dofs_per_cell() == nm, ExcInternalError());

  // [i][q], derivatives on the reference cell
  std::vector<double> dbasis[dim];
  for (unsigned int d = 0; d < dim; ++d)
    {
      dbasis[d].resize(nm * nq);
      for (unsigned int i = 0; i < nm; ++i)
        for (unsigned int q = 0; q < nq; ++q)
          dbasis[d][i * nq + q] = fe_p.shape_grad(i, quadrature.point(q))[d];
    }

  const Kernel          kernel(n_cells, dbasis[0], dbasis[1], dbasis[2], {lambda, mu});
  typename Kernel::View d_G("G", n_cells * 10 * nq), d_in("in", n_cells * 3 * nm),
    d_out("out", n_cells * 3 * nm);
  auto G   = Kokkos::create_mirror_view(d_G);
  auto in  = Kokkos::create_mirror_view(d_in);
  auto out = Kokkos::create_mirror_view(d_out);

  std::mt19937                           gen(7);
  std::uniform_real_distribution<double> dist(-1., 1.);

  std::vector<Vector<double>> u(n_cells, Vector<double>(n_dofs)), reference(n_cells);
  double                      jacobian_variation = 0.;
  unsigned int                e                  = 0;
  for (const auto &cell : tria.active_cell_iterators())
    {
      fe_values.reinit(cell);

      for (unsigned int q = 0; q < nq; ++q)
        {
          const std::size_t base = e * 10 * nq + q;
          G(base)                = fe_values.JxW(q);
          for (unsigned int d = 0; d < dim; ++d)
            for (unsigned int x = 0; x < dim; ++x)
              {
                G(base + (1 + 3 * d + x) * nq) = fe_values.inverse_jacobian(q)[d][x];
                jacobian_variation             = std::max(jacobian_variation,
                                              std::abs(fe_values.inverse_jacobian(q)[d][x] -
                                                       fe_values.inverse_jacobian(0)[d][x]));
              }
        }

      for (unsigned int comp = 0; comp < dim; ++comp)
        for (unsigned int i = 0; i < nm; ++i)
          {
            const double value                          = dist(gen);
            in((comp * n_cells + e) * nm + i)           = value;
            u[e](fe.component_to_system_index(comp, i)) = value;
          }

      const FEValuesExtractors::Vector displacement(0);
      FullMatrix<double>               matrix(n_dofs, n_dofs);
      for (unsigned int q = 0; q < nq; ++q)
        for (unsigned int i = 0; i < n_dofs; ++i)
          for (unsigned int j = 0; j < n_dofs; ++j)
            matrix(i, j) += (lambda * fe_values[displacement].divergence(i, q) *
                               fe_values[displacement].divergence(j, q) +
                             2. * mu *
                               scalar_product(fe_values[displacement].symmetric_gradient(i, q),
                                              fe_values[displacement].symmetric_gradient(j, q))) *
                            fe_values.JxW(q);
      reference[e].reinit(n_dofs);
      matrix.vmult(reference[e], u[e]);
      ++e;
    }
  // the cells are curved
  AssertThrow(jacobian_variation > 1e-2, ExcInternalError());

  Kokkos::deep_copy(d_G, G);
  Kokkos::deep_copy(d_in, in);
  kernel.apply(d_G, d_in, d_out, n_teams);
  Kokkos::fence();
  Kokkos::deep_copy(out, d_out);

  double error = 0., norm = 0.;
  for (unsigned int e = 0; e < n_cells; ++e)
    for (unsigned int comp = 0; comp < dim; ++comp)
      for (unsigned int i = 0; i < nm; ++i)
        {
          const double expected = reference[e](fe.component_to_system_index(comp, i));
          error = std::max(error, std::abs(out((comp * n_cells + e) * nm + i) - expected));
          norm  = std::max(norm, std::abs(expected));
        }

  if (error < 1e-12 * norm)
    deallog << "OK" << std::endl;
  else
    deallog << "relative error " << error / norm << std::endl;
}



int
main(int argc, char *argv[])
{
  Kokkos::ScopeGuard kokkos(argc, argv);
  initlog();

  for (const unsigned int n_teams : {1u, 2u})
    {
      // the benchmark's quadrature
      test<1, 14, 256>(QWitherdenVincentSimplex<3>(3), n_teams);
      test<2, 35, 256>(QWitherdenVincentSimplex<3>(4), n_teams);
      test<3, 59, 256>(QWitherdenVincentSimplex<3>(5), n_teams);
      // fewer points
      test<1, 6, 256>(QGaussSimplex<3>(2), n_teams);
      test<2, 14, 256>(QGaussSimplex<3>(3), n_teams);
      // smaller teams
      test<1, 14, 64>(QWitherdenVincentSimplex<3>(3), n_teams);
      test<2, 35, 64>(QWitherdenVincentSimplex<3>(4), n_teams);
      test<3, 59, 64>(QWitherdenVincentSimplex<3>(5), n_teams);
    }
}
