// Timing of the elasticity residual (grad v, P(grad u)) on tetrahedra with
// the kernel of kernels/elasticity_benchmark_kernel_tet.h and the materials
// of kernels/portable_local_elasticity_operator.h: FE_SimplexP(degree) on a
// cube of straight tetrahedra, element-local vectors (no gather/scatter),
// u the interpolation of a smooth displacement. One rank.
//
//   ./program degree [n_elements (default 2^20)] [n_repetitions (default 10)]
//             [material linear|svk|ogden (default svk)]
//             [n_q_points (default: the second of the list)]
//             [geometry affine|points (default affine)]
//             [layout benchmark|packed|element (default benchmark)]
//
//   n_q_points: 1, 6, 14 for degree 1; 6, 14, 35 for degree 2; 14, 35, 59 for
//               degree 3 (QGaussSimplex(1 .. 4), QWitherdenVincentSimplex(5)).
//               The first one is exact for the linear material.
//   geometry:   affine: det J and the inverse Jacobian once per element;
//               points: the 10 values per quadrature point of the benchmark
//   layout:     benchmark: the batches of the benchmark kernel; packed: its
//               batches with a thread per (element, quadrature point) for
//               all threads; element: one thread per element
//
// Timings after one warm-up run. Throughput in element DoFs
// (3 n_shape_functions per element) and in the DoFs of the mesh.
//
// With geometry = affine also Portable::TetElasticityOperator::vmult() on
// the same mesh: the same kernel on the vectors of the DoFHandler, with
// gather/scatter, no constrained DoFs, and vmult_linearized() at u.

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/timer.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/vector_tools.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "kernels/elasticity_tet_element_kernel.h"
#include "operators/portable_elasticity_operator.h"
#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;

using Number = double;

using MaterialLinear = Portable::LinearElasticMaterial<3, Number>;
using MaterialSvk    = Portable::SaintVenantKirchhoffMaterial<3, Number>;
using MaterialOgden  = Portable::OgdenMaterial<3, Number>;

// as in performance_tests/elasticity_residual
template <typename Material>
Material
make_material()
{
  if constexpr (std::is_same_v<Material, MaterialOgden>)
    return Material{6.24, 16.714, 935., 4.456, 2.1e4};
  else
    return Material{1.7, 0.6};
}



// |grad u| < 0.2, J > 0
double
displacement(const Point<3> &p, const unsigned int c)
{
  return 0.05 * std::sin(2. * p[(c + 1) % 3] + p[(c + 2) % 3]);
}



struct DisplacementFunction : public Function<3>
{
  DisplacementFunction()
    : Function<3>(3)
  {}

  double
  value(const Point<3> &p, const unsigned int c) const override
  {
    return displacement(p, c);
  }
};



Quadrature<3>
make_quadrature(const unsigned int nq)
{
  switch (nq)
    {
      case 1:
        return QGaussSimplex<3>(1);
      case 6:
        return QGaussSimplex<3>(2);
      case 14:
        return QGaussSimplex<3>(3);
      case 35:
        return QGaussSimplex<3>(4);
      case 59:
        return QWitherdenVincentSimplex<3>(5);
      default:
        AssertThrow(false, ExcNotImplemented());
        return Quadrature<3>();
    }
}



template <unsigned int degree,
          unsigned int nq,
          typename Material,
          bool                 affine,
          Benchmark::TetLayout layout>
int
run(const std::string &material_name, const std::size_t target_elements, const int n_repetitions)
{
  constexpr unsigned int dim = 3;
  constexpr unsigned int nm  = (degree + 1) * (degree + 2) * (degree + 3) / 6;
  using Stress               = Portable::internal::BenchmarkStress<Number, Material>;
  using Kernel               = Benchmark::TetKernel<layout, Number, nm, nq, Stress, affine>;

  Timer setup_timer;

  // n^3 cubes, each split into tetrahedra
  Triangulation<dim> tria;
  {
    Triangulation<dim> one;
    GridGenerator::subdivided_hyper_cube_with_simplices(one, 1);
    const unsigned int n = std::max<long>(
      1, std::lround(std::cbrt(static_cast<double>(target_elements) / one.n_active_cells())));
    GridGenerator::subdivided_hyper_cube_with_simplices(tria, n);
  }
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> result = p;
      result[0] += 0.05 * std::sin(2. * p[1]) * p[2];
      result[1] += 0.05 * std::sin(3. * p[2]) * p[0];
      result[2] += 0.05 * std::sin(2. * p[0]) * p[1];
      return result;
    },
    tria);
  const std::size_t nelmt = tria.n_active_cells();

  const FE_SimplexP<dim>         fe(degree);
  const Quadrature<dim>          quadrature = make_quadrature(nq);
  const std::vector<Point<dim>> &nodes      = fe.get_unit_support_points();
  AssertThrow(quadrature.size() == nq && fe.n_dofs_per_cell() == nm, ExcInternalError());

  types::global_dof_index n_mesh_dofs = 0;
  {
    DoFHandler<dim> dof_handler(tria);
    dof_handler.distribute_dofs(fe);
    n_mesh_dofs = dim * dof_handler.n_dofs();
  }

  // [i][q], derivatives on the reference cell
  std::vector<Number> dbasis[dim];
  for (unsigned int d = 0; d < dim; ++d)
    {
      dbasis[d].resize(nm * nq);
      for (unsigned int i = 0; i < nm; ++i)
        for (unsigned int q = 0; q < nq; ++q)
          dbasis[d][i * nq + q] = fe.shape_grad(i, quadrature.point(q))[d];
    }

  const std::vector<Number> weights(quadrature.get_weights().begin(),
                                    quadrature.get_weights().end());
  const Kernel              kernel(nelmt,
                      dbasis[0],
                      dbasis[1],
                      dbasis[2],
                      Stress{make_material<Material>()},
                      affine ? weights : std::vector<Number>());
  const unsigned int        n_teams = kernel.default_n_teams();

  typename Kernel::View d_G("G", nelmt * Kernel::geometry_size());
  typename Kernel::View d_in("in", nelmt * dim * nm);
  typename Kernel::View d_out("out", nelmt * dim * nm);
  {
    auto G  = Kokkos::create_mirror_view(d_G);
    auto in = Kokkos::create_mirror_view(d_in);

    std::size_t e = 0;
    for (const auto &cell : tria.active_cell_iterators())
      {
        // x = v_0 + jacobian xi
        Tensor<2, dim> jacobian;
        for (unsigned int d = 0; d < dim; ++d)
          for (unsigned int x = 0; x < dim; ++x)
            jacobian[x][d] = cell->vertex(d + 1)[x] - cell->vertex(0)[x];
        const Tensor<2, dim> inverse = invert(jacobian);
        const double         det     = determinant(jacobian);

#ifdef DEBUG
        if (e == 0)
          {
            const MappingFE<dim> mapping(FE_SimplexP<dim>(1));
            FEValues<dim>        fe_values(mapping,
                                    fe,
                                    quadrature,
                                    update_JxW_values | update_inverse_jacobians);
            fe_values.reinit(cell);
            Assert(std::abs(fe_values.JxW(0) - det * quadrature.weight(0)) < 1e-12 * det,
                   ExcInternalError());
            Assert((Tensor<2, dim>(fe_values.inverse_jacobian(0)) - inverse).norm() <
                     1e-12 * inverse.norm(),
                   ExcInternalError());
          }
#endif

        const std::size_t base = e * Kernel::geometry_size();
        if (affine)
          {
            G(base) = det;
            for (unsigned int d = 0; d < dim; ++d)
              for (unsigned int x = 0; x < dim; ++x)
                G(base + 1 + 3 * d + x) = inverse[d][x];
          }
        else
          for (unsigned int q = 0; q < nq; ++q)
            {
              G(base + q) = det * weights[q];
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int x = 0; x < dim; ++x)
                  G(base + (1 + 3 * d + x) * nq + q) = inverse[d][x];
            }

        for (unsigned int i = 0; i < nm; ++i)
          {
            const Point<dim> p = cell->vertex(0) + jacobian * nodes[i];
            for (unsigned int c = 0; c < dim; ++c)
              in((c * nelmt + e) * nm + i) = displacement(p, c);
          }
        ++e;
      }
    Kokkos::deep_copy(d_G, G);
    Kokkos::deep_copy(d_in, in);
  }
  const double setup_time = setup_timer.wall_time();

  kernel.apply(d_G, d_in, d_out, n_teams);
  Kokkos::fence();

  std::vector<double> times;
  for (int r = 0; r < n_repetitions; ++r)
    {
      Kokkos::Timer timer;
      kernel.apply(d_G, d_in, d_out, n_teams);
      Kokkos::fence();
      times.push_back(timer.seconds());
    }
  std::sort(times.begin(), times.end());
  const double t_min    = times.front();
  const double t_median = times[times.size() / 2];

  Number sum = 0.;
  Kokkos::parallel_reduce(
    d_out.size(),
    KOKKOS_LAMBDA(const std::size_t i, Number &value) { value += d_out(i) * d_out(i); },
    sum);

  const double n_element_dofs = static_cast<double>(dim) * nm * nelmt;
  const double bytes =
    (2. * n_element_dofs + static_cast<double>(Kernel::geometry_size()) * nelmt) * sizeof(Number);

  std::cout << material_name << " degree=" << degree << " n_q_points=" << nq
            << " geometry=" << (affine ? "affine" : "points") << " layout="
            << (layout == Benchmark::TetLayout::benchmark ?
                  "benchmark" :
                  (layout == Benchmark::TetLayout::packed ? "packed" : "element"))
            << " elements=" << nelmt << " elements/batch=" << Kernel::nelmtPerBatch
            << " teams=" << n_teams << " threads/team=" << Kernel::team_size()
            << " execution space=" << Kokkos::DefaultExecutionSpace::name() << std::endl
            << "  setup " << std::setprecision(3) << setup_time << " s, mesh dofs " << n_mesh_dofs
            << ", element dofs " << static_cast<std::size_t>(n_element_dofs) << std::endl
            << "  time min " << std::setprecision(4) << 1e3 * t_min << " ms, median "
            << 1e3 * t_median << " ms" << std::endl
            << "  " << 1e-9 * n_mesh_dofs / t_min << " GDoFs/s (mesh), "
            << 1e-9 * n_element_dofs / t_min << " GDoFs/s (element), " << 1e-9 * bytes / t_min
            << " GB/s (vectors and geometry), min time" << std::endl
            << "  check " << std::scientific << std::setprecision(8) << std::sqrt(sum)
            << std::defaultfloat << std::endl;

  if constexpr (affine)
    {
      using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

      Timer               operator_timer;
      const FESystem<dim> fe_system(fe, dim);
      DoFHandler<dim>     dof_handler(tria);
      dof_handler.distribute_dofs(fe_system);
      AffineConstraints<Number> constraints;
      constraints.close();
      // level 0: nothing stored, grad u recomputed from u
      using Level0 = Portable::RecomputedLinearization<dim, Number, Material>;
      const Portable::TetElasticityOperator<static_cast<int>(degree), Number, Level0, nq, layout>
        op(dof_handler, constraints, quadrature, make_material<Material>());

      VectorType u, result;
      op.initialize_dof_vector(u);
      op.initialize_dof_vector(result);
      {
        LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(u.get_partitioner());
        VectorTools::interpolate(MappingFE<dim>(FE_SimplexP<dim>{1}),
                                 dof_handler,
                                 DisplacementFunction(),
                                 host);
        u.import_elements(host, VectorOperation::insert);
      }
      const double operator_setup_time = operator_timer.wall_time();

      op.vmult(result, u);
      Kokkos::fence();
      std::vector<double> operator_times;
      for (int r = 0; r < n_repetitions; ++r)
        {
          Kokkos::Timer timer;
          op.vmult(result, u);
          Kokkos::fence();
          operator_times.push_back(timer.seconds());
        }
      std::sort(operator_times.begin(), operator_times.end());
      const double o_min    = operator_times.front();
      const double o_median = operator_times[operator_times.size() / 2];

      std::cout << "  operator: setup " << std::setprecision(3) << operator_setup_time
                << " s, time min " << std::setprecision(4) << 1e3 * o_min << " ms, median "
                << 1e3 * o_median << " ms" << std::endl
                << "  operator: " << 1e-9 * n_mesh_dofs / o_min << " GDoFs/s (mesh), "
                << o_min / t_min << " x the time of the kernel" << std::endl
                << "  operator: norm " << std::scientific << std::setprecision(8)
                << result.l2_norm() << std::defaultfloat << std::endl;

      // the operator linearized at u, in the direction u
      op.vmult_linearized(result, u, u);
      Kokkos::fence();
      std::vector<double> linearized_times;
      for (int r = 0; r < n_repetitions; ++r)
        {
          Kokkos::Timer timer;
          op.vmult_linearized(result, u, u);
          Kokkos::fence();
          linearized_times.push_back(timer.seconds());
        }
      std::sort(linearized_times.begin(), linearized_times.end());
      const double l_min    = linearized_times.front();
      const double l_median = linearized_times[linearized_times.size() / 2];

      std::cout << "  linearized: time min " << std::setprecision(4) << 1e3 * l_min
                << " ms, median " << 1e3 * l_median << " ms" << std::endl
                << "  linearized: " << 1e-9 * n_mesh_dofs / l_min << " GDoFs/s (mesh), "
                << l_min / o_min << " x the time of the operator" << std::endl
                << "  linearized: norm " << std::scientific << std::setprecision(8)
                << result.l2_norm() << std::defaultfloat << std::endl;
    }
  std::cout << std::endl;
  return 0;
}



// the three quadratures of a degree
template <unsigned int degree, unsigned int nq_0, unsigned int nq_1, unsigned int nq_2>
struct Points
{
  template <typename Material, bool affine, Benchmark::TetLayout layout>
  static int
  run(const std::string &material_name,
      const unsigned int nq,
      const std::size_t  n_elements,
      const int          n_repetitions)
  {
    const unsigned int n_q_points = (nq == 0) ? nq_1 : nq;
    if (n_q_points == nq_0)
      return ::run<degree, nq_0, Material, affine, layout>(material_name,
                                                           n_elements,
                                                           n_repetitions);
    if (n_q_points == nq_1)
      return ::run<degree, nq_1, Material, affine, layout>(material_name,
                                                           n_elements,
                                                           n_repetitions);
    if (n_q_points == nq_2)
      return ::run<degree, nq_2, Material, affine, layout>(material_name,
                                                           n_elements,
                                                           n_repetitions);
    std::cerr << "n_q_points must be " << nq_0 << ", " << nq_1 << " or " << nq_2 << " for degree "
              << degree << std::endl;
    return 1;
  }
};



template <typename Material, bool affine, Benchmark::TetLayout layout>
int
run_degree(const std::string &material_name,
           const int          degree,
           const unsigned int nq,
           const std::size_t  n_elements,
           const int          n_repetitions)
{
  switch (degree)
    {
      case 1:
        return Points<1, 1, 6, 14>::run<Material, affine, layout>(material_name,
                                                                  nq,
                                                                  n_elements,
                                                                  n_repetitions);
      case 2:
        return Points<2, 6, 14, 35>::run<Material, affine, layout>(material_name,
                                                                   nq,
                                                                   n_elements,
                                                                   n_repetitions);
      case 3:
        return Points<3, 14, 35, 59>::run<Material, affine, layout>(material_name,
                                                                    nq,
                                                                    n_elements,
                                                                    n_repetitions);
      default:
        std::cerr << "degree must be in [1, 3]" << std::endl;
        return 1;
    }
}



template <typename Material, bool affine>
int
run_layout(const std::string &material_name,
           const std::string &layout,
           const int          degree,
           const unsigned int nq,
           const std::size_t  n_elements,
           const int          n_repetitions)
{
  using Benchmark::TetLayout;
  if (layout == "benchmark")
    return run_degree<Material, affine, TetLayout::benchmark>(
      material_name, degree, nq, n_elements, n_repetitions);
  if (layout == "packed")
    return run_degree<Material, affine, TetLayout::packed>(
      material_name, degree, nq, n_elements, n_repetitions);
  if (layout == "element")
    return run_degree<Material, affine, TetLayout::element>(
      material_name, degree, nq, n_elements, n_repetitions);
  std::cerr << "layout must be benchmark, packed or element" << std::endl;
  return 1;
}



template <typename Material>
int
run_geometry(const std::string &material_name,
             const std::string &geometry,
             const std::string &layout,
             const int          degree,
             const unsigned int nq,
             const std::size_t  n_elements,
             const int          n_repetitions)
{
  if (geometry == "affine")
    return run_layout<Material, true>(material_name, layout, degree, nq, n_elements, n_repetitions);
  if (geometry == "points")
    return run_layout<Material, false>(
      material_name, layout, degree, nq, n_elements, n_repetitions);
  std::cerr << "geometry must be affine or points" << std::endl;
  return 1;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  AssertThrow(Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1, ExcMessage("one rank only"));

  if (argc < 2)
    {
      std::cerr << "usage: " << argv[0]
                << " degree [n_elements (default 2^20)] [n_repetitions (default 10)]"
                   " [material linear|svk|ogden (default svk)] [n_q_points]"
                   " [geometry affine|points (default affine)]"
                   " [layout benchmark|packed|element (default benchmark)]"
                << std::endl;
      return 1;
    }

  const int          degree        = std::atoi(argv[1]);
  const std::size_t  n_elements    = (argc > 2) ? std::atoll(argv[2]) : (1ull << 20);
  const int          n_repetitions = (argc > 3) ? std::atoi(argv[3]) : 10;
  const std::string  material      = (argc > 4) ? argv[4] : "svk";
  const unsigned int nq            = (argc > 5) ? std::atoi(argv[5]) : 0;
  const std::string  geometry      = (argc > 6) ? argv[6] : "affine";
  const std::string  layout        = (argc > 7) ? argv[7] : "benchmark";

  if (material == "linear")
    return run_geometry<MaterialLinear>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
  if (material == "svk")
    return run_geometry<MaterialSvk>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
  if (material == "ogden")
    return run_geometry<MaterialOgden>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
  std::cerr << "material must be linear, svk or ogden" << std::endl;
  return 1;
}
