// Benchmark::LinearElasticityTetKernel
// (kernels/elasticity_benchmark_kernel_tet.h) with the materials of
// kernels/portable_local_elasticity_operator.h and with affine elements:
// the residual (grad v, P(grad u)) against FEValues with
// FE_SimplexP(degree), for the interpolation of a smooth displacement, with
// one geometry per element on straight tetrahedra and one per quadrature
// point on curved ones.

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <Kokkos_Core.hpp>

#include <string>

#include "../tests.h"

#include "kernels/elasticity_benchmark_kernel_tet.h"
#include "operators/portable_elasticity_operator.h"

using namespace dealii;

using MaterialLinear = Portable::LinearElasticMaterial<3, double>;
using MaterialSvk    = Portable::SaintVenantKirchhoffMaterial<3, double>;
using MaterialOgden  = Portable::OgdenMaterial<3, double>;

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



// |grad u| < 0.2
double
displacement(const Point<3> &p, const unsigned int c)
{
  return 0.05 * std::sin(2. * p[(c + 1) % 3] + p[(c + 2) % 3]) + 0.03 * p[c] * p[(c + 1) % 3];
}



template <unsigned int degree, unsigned int nq, bool affine, typename Material>
void
test(const std::string   &name,
     const Material      &material,
     const Quadrature<3> &quadrature,
     const unsigned int   n_teams)
{
  constexpr unsigned int dim = 3;
  constexpr unsigned int nm  = (degree + 1) * (degree + 2) * (degree + 3) / 6;
  using Stress               = Portable::internal::BenchmarkStress<double, Material>;
  using Kernel = Benchmark::LinearElasticityTetKernel<double, nm, nq, Stress, 256, affine>;

  deallog << name << ", degree = " << degree << ", n_q_points = " << nq
          << (affine ? ", affine" : ", curved") << ", teams = " << n_teams << std::endl;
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
  if (!affine)
    {
      tria.set_all_manifold_ids(0);
      tria.set_manifold(0, manifold);
    }

  const FE_SimplexP<dim> fe(degree);
  const MappingFE<dim>   mapping(FE_SimplexP<dim>(affine ? 1 : 2));
  FEValues<dim>          fe_values(mapping,
                          fe,
                          quadrature,
                          update_gradients | update_JxW_values | update_inverse_jacobians);
  FEValues<dim>          fe_values_nodes(mapping,
                                fe,
                                Quadrature<dim>(fe.get_unit_support_points()),
                                update_quadrature_points);
  const unsigned int     n_cells = tria.n_active_cells();
  AssertThrow(fe.n_dofs_per_cell() == nm, ExcInternalError());

  // [i][q], derivatives on the reference cell
  std::vector<double> dbasis[dim];
  for (unsigned int d = 0; d < dim; ++d)
    {
      dbasis[d].resize(nm * nq);
      for (unsigned int i = 0; i < nm; ++i)
        for (unsigned int q = 0; q < nq; ++q)
          dbasis[d][i * nq + q] = fe.shape_grad(i, quadrature.point(q))[d];
    }

  const Kernel          kernel(n_cells,
                      dbasis[0],
                      dbasis[1],
                      dbasis[2],
                      Stress{material},
                      affine ? quadrature.get_weights() : std::vector<double>());
  const unsigned int    g_stride = affine ? 1 : nq;
  typename Kernel::View d_G("G", n_cells * Kernel::geometry_size()), d_in("in", n_cells * 3 * nm),
    d_out("out", n_cells * 3 * nm);
  auto G   = Kokkos::create_mirror_view(d_G);
  auto in  = Kokkos::create_mirror_view(d_in);
  auto out = Kokkos::create_mirror_view(d_out);

  std::vector<double> reference(n_cells * 3 * nm);
  unsigned int        e = 0;
  for (const auto &cell : tria.active_cell_iterators())
    {
      fe_values.reinit(cell);
      fe_values_nodes.reinit(cell);

      for (unsigned int q = 0; q < (affine ? 1 : nq); ++q)
        {
          const std::size_t base = e * Kernel::geometry_size() + q;
          G(base) = affine ? fe_values.JxW(q) / quadrature.weight(q) : fe_values.JxW(q);
          for (unsigned int d = 0; d < dim; ++d)
            for (unsigned int x = 0; x < dim; ++x)
              G(base + (1 + 3 * d + x) * g_stride) = fe_values.inverse_jacobian(q)[d][x];
        }

      for (unsigned int comp = 0; comp < dim; ++comp)
        for (unsigned int i = 0; i < nm; ++i)
          in((comp * n_cells + e) * nm + i) =
            displacement(fe_values_nodes.quadrature_point(i), comp);

      for (unsigned int q = 0; q < nq; ++q)
        {
          Tensor<2, dim> grad_u;
          for (unsigned int comp = 0; comp < dim; ++comp)
            for (unsigned int i = 0; i < nm; ++i)
              grad_u[comp] += in((comp * n_cells + e) * nm + i) * fe_values.shape_grad(i, q);
          const Tensor<2, dim> P = material.stress(grad_u);
          for (unsigned int comp = 0; comp < dim; ++comp)
            for (unsigned int i = 0; i < nm; ++i)
              reference[(comp * n_cells + e) * nm + i] +=
                P[comp] * fe_values.shape_grad(i, q) * fe_values.JxW(q);
        }
      ++e;
    }

  Kokkos::deep_copy(d_G, G);
  Kokkos::deep_copy(d_in, in);
  kernel.apply(d_G, d_in, d_out, n_teams);
  Kokkos::fence();
  Kokkos::deep_copy(out, d_out);

  double error = 0., norm = 0.;
  for (unsigned int i = 0; i < reference.size(); ++i)
    {
      error = std::max(error, std::abs(out(i) - reference[i]));
      norm  = std::max(norm, std::abs(reference[i]));
    }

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
  Kokkos::ScopeGuard kokkos(argc, argv);
  initlog();

  const MaterialLinear linear{1.7, 0.6};
  const MaterialSvk    svk{1.7, 0.6};
  const MaterialOgden  ogden{6.24, 16.714, 935., 4.456, 2.1e4};

  for (const unsigned int n_teams : {1u, 2u})
    {
      // affine elements, the smallest quadrature exact for the linear material
      test<1, 1, true>("linear", linear, QGaussSimplex<3>(1), n_teams);
      test<2, 6, true>("linear", linear, QGaussSimplex<3>(2), n_teams);
      test<3, 14, true>("linear", linear, QGaussSimplex<3>(3), n_teams);
      test<2, 14, true>("svk", svk, QGaussSimplex<3>(3), n_teams);
      test<2, 14, true>("ogden", ogden, QGaussSimplex<3>(3), n_teams);
      test<3, 35, true>("ogden", ogden, QGaussSimplex<3>(4), n_teams);
      // one geometry per quadrature point
      test<2, 35, false>("svk", svk, QGaussSimplex<3>(4), n_teams);
      test<1, 14, false>("ogden", ogden, QGaussSimplex<3>(3), n_teams);
    }
}
