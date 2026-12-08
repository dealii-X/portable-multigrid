// The kernels for tetrahedra with data per quadrature point
// (Portable::internal::TetPointStress): the residual that stores the
// linearization data of the material, and the operator linearized at it
// reading the data, both against FEValues, for all storage levels of the
// materials and the three layouts of the threads, on 320 elements.

#include "elasticity_benchmark_kernel_tet_common.h"

#include "operators/portable_tet_elasticity_operator.h"

template <Portable::OgdenLinearization level>
using MaterialOgdenLevel =
  Portable::OgdenMaterial<3, double, Portable::EigenSolver::closed_form, level>;

double
direction(const Point<3> &p, const unsigned int c)
{
  return std::cos(1.5 * p[c] - p[(c + 1) % 3]) + 0.4 * p[(c + 2) % 3] * p[c];
}



template <unsigned int degree,
          unsigned int nq,
          bool         affine,
          typename Material,
          Benchmark::TetLayout layout>
void
test_stored(const std::string &name, const Material &material, const Quadrature<3> &quadrature)
{
  constexpr unsigned int dim = 3;
  constexpr unsigned int nm  = (degree + 1) * (degree + 2) * (degree + 3) / 6;
  using Store                = Portable::internal::TetPointStress<double, Material, false>;
  using Linearized           = Portable::internal::TetPointStress<double, Material, true>;
  using StoreKernel          = Benchmark::TetKernel<layout, double, nm, nq, Store, affine>;
  using LinearizedKernel     = Benchmark::TetKernel<layout, double, nm, nq, Linearized, affine>;
  using StoredData           = typename Store::StoredData;

  deallog << name << ", " << StoredData::n_components
          << " numbers per point, degree = " << degree << ", n_q_points = " << nq
          << (affine ? ", affine, " : ", curved, ")
          << (layout == Benchmark::TetLayout::benchmark ?
                "benchmark" :
                (layout == Benchmark::TetLayout::packed ? "packed" : "element"))
          << std::endl;
  AssertThrow(quadrature.size() == nq, ExcInternalError());

  const Deformation<false>    push_forward;
  const Deformation<true>     pull_back;
  const FunctionManifold<dim> manifold(push_forward, pull_back);
  Triangulation<dim>          tria;
  GridGenerator::subdivided_hyper_cube_with_simplices(tria, 4);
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

  // [i][q], derivatives on the reference cell
  std::vector<double> dbasis[dim];
  for (unsigned int d = 0; d < dim; ++d)
    {
      dbasis[d].resize(nm * nq);
      for (unsigned int i = 0; i < nm; ++i)
        for (unsigned int q = 0; q < nq; ++q)
          dbasis[d][i * nq + q] = fe.shape_grad(i, quadrature.point(q))[d];
    }

  StoredData stored;
  if (StoredData::n_components > 0)
    stored.values = typename StoredData::ViewType("stored", std::size_t(n_cells) * nq);

  const std::vector<double> weights = affine ? quadrature.get_weights() : std::vector<double>();
  const StoreKernel         store_kernel(
    n_cells, dbasis[0], dbasis[1], dbasis[2], Store{material, stored}, weights);
  const LinearizedKernel linearized_kernel(
    n_cells, dbasis[0], dbasis[1], dbasis[2], Linearized{material, stored}, weights);

  const unsigned int         g_stride = affine ? 1 : nq;
  const std::size_t          n        = n_cells * 3 * nm;
  Kokkos::View<double *> d_G("G", n_cells * StoreKernel::geometry_size()), d_u("u", n),
    d_du("du", n), d_out("out", n);
  auto G   = Kokkos::create_mirror_view(d_G);
  auto u   = Kokkos::create_mirror_view(d_u);
  auto du  = Kokkos::create_mirror_view(d_du);
  auto out = Kokkos::create_mirror_view(d_out);

  std::vector<double> residual(n), tangent(n);
  unsigned int        e = 0;
  for (const auto &cell : tria.active_cell_iterators())
    {
      fe_values.reinit(cell);
      fe_values_nodes.reinit(cell);

      for (unsigned int q = 0; q < (affine ? 1 : nq); ++q)
        {
          const std::size_t base = e * StoreKernel::geometry_size() + q;
          G(base) = affine ? fe_values.JxW(q) / quadrature.weight(q) : fe_values.JxW(q);
          for (unsigned int d = 0; d < dim; ++d)
            for (unsigned int x = 0; x < dim; ++x)
              G(base + (1 + 3 * d + x) * g_stride) = fe_values.inverse_jacobian(q)[d][x];
        }

      for (unsigned int comp = 0; comp < dim; ++comp)
        for (unsigned int i = 0; i < nm; ++i)
          {
            const std::size_t index = (comp * n_cells + e) * nm + i;
            u(index)                = displacement(fe_values_nodes.quadrature_point(i), comp);
            du(index)               = direction(fe_values_nodes.quadrature_point(i), comp);
          }

      for (unsigned int q = 0; q < nq; ++q)
        {
          Tensor<2, dim> grad_u, grad_du;
          for (unsigned int comp = 0; comp < dim; ++comp)
            for (unsigned int i = 0; i < nm; ++i)
              {
                const std::size_t index = (comp * n_cells + e) * nm + i;
                grad_u[comp] += u(index) * fe_values.shape_grad(i, q);
                grad_du[comp] += du(index) * fe_values.shape_grad(i, q);
              }
          const Tensor<2, dim> P  = material.stress(grad_u);
          const Tensor<2, dim> dP = material.linearized_stress(grad_u, grad_du);
          for (unsigned int comp = 0; comp < dim; ++comp)
            for (unsigned int i = 0; i < nm; ++i)
              {
                const std::size_t index = (comp * n_cells + e) * nm + i;
                residual[index] += P[comp] * fe_values.shape_grad(i, q) * fe_values.JxW(q);
                tangent[index] += dP[comp] * fe_values.shape_grad(i, q) * fe_values.JxW(q);
              }
        }
      ++e;
    }

  Kokkos::deep_copy(d_G, G);
  Kokkos::deep_copy(d_u, u);
  Kokkos::deep_copy(d_du, du);

  // Ogden: exponent 16.7
  const double tolerance = (name.find("ogden") == 0) ? 1e-10 : 1e-12;
  const auto   compare   = [&](const std::string &what, const std::vector<double> &reference)
  {
    Kokkos::fence();
    Kokkos::deep_copy(out, d_out);
    double error = 0., norm = 0.;
    for (std::size_t i = 0; i < n; ++i)
      {
        error = std::max(error, std::abs(out(i) - reference[i]));
        norm  = std::max(norm, std::abs(reference[i]));
      }
    if (norm > 0. && error < tolerance * norm)
      deallog << what << " OK" << std::endl;
    else
      deallog << what << " relative error " << error / norm << std::endl;
  };

  store_kernel.apply(d_G, d_u, d_out, 2);
  compare("residual", residual);

  // twice: the data is only read
  for (unsigned int i = 0; i < 2; ++i)
    {
      Kokkos::deep_copy(d_out, 0.);
      linearized_kernel.apply(d_G, d_du, d_out, 2);
      compare("linearized", tangent);
    }
}



template <typename Material>
void
test_layouts(const std::string &name, const Material &material)
{
  using Benchmark::TetLayout;
  test_stored<2, 14, true, Material, TetLayout::benchmark>(name, material, QGaussSimplex<3>(3));
  test_stored<2, 14, true, Material, TetLayout::packed>(name, material, QGaussSimplex<3>(3));
  test_stored<2, 14, true, Material, TetLayout::element>(name, material, QGaussSimplex<3>(3));
}



int
main(int argc, char *argv[])
{
  Kokkos::ScopeGuard kokkos(argc, argv);
  initlog();

  using Level = Portable::OgdenLinearization;
  using Benchmark::TetLayout;

  const MaterialLinear linear{1.7, 0.6};
  const MaterialSvk    svk{1.7, 0.6};
  const MaterialOgdenLevel<Level::gradient>            ogden1{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgdenLevel<Level::eigenvectors>        ogden2{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgdenLevel<Level::stretches>           ogden3{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgdenLevel<Level::stress_coefficients> ogden4{6.24, 16.714, 935., 4.456, 2.1e4};
  const MaterialOgdenLevel<Level::folded>              ogden5{6.24, 16.714, 935., 4.456, 2.1e4};

  test_layouts("linear", linear);
  test_layouts("svk", svk);
  test_layouts("ogden gradient", ogden1);
  test_layouts("ogden eigenvectors", ogden2);
  test_layouts("ogden stretches", ogden3);
  test_layouts("ogden stress coefficients", ogden4);
  test_layouts("ogden folded", ogden5);

  // other degrees, one geometry per quadrature point
  test_stored<1, 6, true, decltype(ogden4), TetLayout::element>("ogden stress coefficients",
                                                                 ogden4,
                                                                 QGaussSimplex<3>(2));
  test_stored<3, 35, true, decltype(ogden5), TetLayout::packed>("ogden folded",
                                                                ogden5,
                                                                QGaussSimplex<3>(4));
  test_stored<3, 14, true, decltype(ogden2), TetLayout::element>("ogden eigenvectors",
                                                                 ogden2,
                                                                 QGaussSimplex<3>(3));
  test_stored<2, 14, false, MaterialSvk, TetLayout::element>("svk", svk, QGaussSimplex<3>(3));
  test_stored<2, 14, false, decltype(ogden5), TetLayout::packed>("ogden folded",
                                                                 ogden5,
                                                                 QGaussSimplex<3>(3));
  test_stored<2, 14, false, decltype(ogden3), TetLayout::benchmark>("ogden stretches",
                                                                    ogden3,
                                                                    QGaussSimplex<3>(3));
}
