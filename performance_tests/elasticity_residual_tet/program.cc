// Timing of the elasticity residual (grad v, P(grad u)) on tetrahedra with
// the kernel of kernels/elasticity_benchmark_kernel_tet.h and the materials
// of kernels/portable_local_elasticity_operator.h: FE_SimplexP(degree) on a
// cube of straight tetrahedra, element-local vectors (no gather/scatter),
// u the interpolation of a smooth displacement. One rank. Number type
// ELASTICITY_RESIDUAL_TET_NUMBER (default double; program_float: float).
//
//   ./program degree [n_elements (default 2^20)] [n_repetitions (default 10)]
//             [material linear|svk|svk0|ogden|ogden0|ogden2|ogden3|ogden4|ogden5
//              (default svk)]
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
//   material:   as performance_tests/elasticity_residual, the name selects
//               what is stored per quadrature point for the linearized
//               operator: linear nothing (it never needs it), svk grad u,
//               ogden grad u, ogden2 .. ogden5 the levels of
//               Portable::OgdenLinearization (eigenvectors, stretches, stress
//               coefficients, folded); svk0, ogden0 nothing, grad u
//               recomputed from u in every application. The kernel alone
//               does not depend on it.
//
// With geometry = affine also Portable::TetElasticityOperator on the same
// mesh, the kernels on the vectors of the DoFHandler with gather/scatter, no
// constrained DoFs: vmult() (operator), evaluate_residual_and_linearize()
// (store), vmult_linearized() at u (linearized) and
// compute_linearized_diagonal() (diagonal); for linear and degree > 1 also
// Portable::TetPolynomialTransfer to degree - 1 (interpolate, prolongate,
// restrict). The materials that store data:
// only with QGaussSimplex(degree + 1), the default of the operator; geometry
// = points: only linear, svk, ogden.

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
#include <type_traits>
#include <vector>

#include "kernels/elasticity_tet_element_kernel.h"
#include "multigrid/portable_tet_polynomial_transfer.h"
#include "operators/portable_elasticity_operator.h"
#include "operators/portable_tet_elasticity_operator.h"

using namespace dealii;

#ifndef ELASTICITY_RESIDUAL_TET_NUMBER
#  define ELASTICITY_RESIDUAL_TET_NUMBER double
#endif
using Number = ELASTICITY_RESIDUAL_TET_NUMBER;

using MaterialLinear = Portable::LinearElasticMaterial<3, Number>;
using MaterialSvk    = Portable::SaintVenantKirchhoffMaterial<3, Number>;
using MaterialOgden  = Portable::OgdenMaterial<3, Number>;

template <Portable::OgdenLinearization level>
using MaterialOgdenLevel =
  Portable::OgdenMaterial<3, Number, Portable::EigenSolver::closed_form, level>;

// nothing stored
template <typename Material>
using Level0 = Portable::RecomputedLinearization<3, Number, Material>;

// the material without its storage level, for the kernel alone
template <typename Material>
struct BaseMaterial
{
  using type                           = Material;
  static constexpr bool is_level_0     = false;
};

template <typename Material>
struct BaseMaterial<Level0<Material>>
{
  using type                       = Material;
  static constexpr bool is_level_0 = true;
};

template <Portable::OgdenLinearization level>
struct BaseMaterial<MaterialOgdenLevel<level>>
{
  using type                       = MaterialOgden;
  static constexpr bool is_level_0 = false;
};

// as in performance_tests/elasticity_residual
template <typename Material>
Material
make_material()
{
  using Base = typename BaseMaterial<Material>::type;
  if constexpr (BaseMaterial<Material>::is_level_0)
    return Material(make_material<Base>());
  else if constexpr (std::is_same_v<Base, MaterialOgden>)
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
  using KernelMaterial       = typename BaseMaterial<Material>::type;
  using Stress               = Portable::internal::BenchmarkStress<Number, KernelMaterial>;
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
                      Stress{make_material<KernelMaterial>()},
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

  std::cout << material_name << " number=" << (std::is_same_v<Number, float> ? "float" : "double")
            << " degree=" << degree << " n_q_points=" << nq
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

  using Operator =
    Portable::TetElasticityOperator<static_cast<int>(degree), Number, Material, nq, layout>;
  // the materials with stored data only with the default quadrature
  constexpr bool with_operator =
    affine && (Operator::n_linearization_components == 0 ||
               nq == Portable::default_tet_n_q_points<static_cast<int>(degree)>);

  if constexpr (with_operator)
    {
      using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

      Timer               operator_timer;
      const FESystem<dim> fe_system(fe, dim);
      DoFHandler<dim>     dof_handler(tria);
      dof_handler.distribute_dofs(fe_system);
      AffineConstraints<Number> constraints;
      constraints.close();
      Operator op(dof_handler, constraints, quadrature, make_material<Material>());

      VectorType u, result;
      op.initialize_dof_vector(u);
      op.initialize_dof_vector(result);
      {
        // in double, then converted to Number
        LinearAlgebra::distributed::Vector<double, MemorySpace::Host> host(u.get_partitioner());
        VectorTools::interpolate(MappingFE<dim>(FE_SimplexP<dim>{1}),
                                 dof_handler,
                                 DisplacementFunction(),
                                 host);
        LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host_number;
        host_number = host;
        u.import_elements(host_number, VectorOperation::insert);
      }
      const double operator_setup_time = operator_timer.wall_time();

      // min and median after one warm-up call
      const auto time = [&](const auto &function)
      {
        function();
        Kokkos::fence();
        std::vector<double> t;
        for (int r = 0; r < n_repetitions; ++r)
          {
            Kokkos::Timer timer;
            function();
            Kokkos::fence();
            t.push_back(timer.seconds());
          }
        std::sort(t.begin(), t.end());
        return std::make_pair(t.front(), t[t.size() / 2]);
      };
      const auto print = [&](const std::string &name,
                             const std::pair<double, double> &t,
                             const double       reference,
                             const std::string &reference_name)
      {
        std::cout << "  " << name << ": time min " << std::setprecision(4) << 1e3 * t.first
                  << " ms, median " << 1e3 * t.second << " ms" << std::endl
                  << "  " << name << ": " << 1e-9 * n_mesh_dofs / t.first << " GDoFs/s (mesh), "
                  << t.first / reference << " x the time of the " << reference_name << std::endl
                  << "  " << name << ": norm " << std::scientific << std::setprecision(8)
                  << result.l2_norm() << std::defaultfloat << std::endl;
      };

      const auto o = time([&]() { op.vmult(result, u); });
      std::cout << "  operator: setup " << std::setprecision(3) << operator_setup_time << " s"
                << std::endl;
      print("operator", o, t_min, "kernel");

      // the residual storing the data; level 0: the residual
      const auto s = time([&]() { op.evaluate_residual_and_linearize(result, u); });
      const double stored_bytes = static_cast<double>(Operator::n_linearization_components) *
                                  sizeof(Number) * nq * nelmt;
      std::cout << "  store: " << Operator::n_linearization_components
                << " numbers per point, " << std::setprecision(4) << stored_bytes / n_mesh_dofs
                << " bytes per mesh DoF, " << 1e-9 * stored_bytes << " GB" << std::endl;
      print("store", s, o.first, "operator");

      // the operator linearized at u, in the direction u
      const auto l = time([&]() { op.vmult_linearized(result, u, u); });
      print("linearized", l, o.first, "operator");

      if constexpr (nq == Portable::default_tet_n_q_points<static_cast<int>(degree)>)
        {
          const auto d = time([&]() { op.compute_linearized_diagonal(result, u); });
          print("diagonal", d, l.first, "linearized operator");
        }

      // the transfer to degree - 1: it does not depend on the material
      if constexpr (degree > 1 && std::is_same_v<Material, MaterialLinear> &&
                    nq == Portable::default_tet_n_q_points<static_cast<int>(degree)>)
        {
          constexpr int coarse_degree = static_cast<int>(degree) - 1;
          using CoarseOperator = Portable::TetElasticityOperator<coarse_degree, Number, Material>;
          using Transfer =
            Portable::TetPolynomialTransfer<coarse_degree, static_cast<int>(degree), Number>;

          const FESystem<dim> fe_coarse(FE_SimplexP<dim>{coarse_degree}, dim);
          DoFHandler<dim>     dof_handler_coarse(tria);
          dof_handler_coarse.distribute_dofs(fe_coarse);
          const CoarseOperator op_coarse(dof_handler_coarse,
                                         constraints,
                                         make_material<Material>());

          Timer    transfer_timer;
          Transfer transfer;
          transfer.reinit(op_coarse, op, constraints, constraints);
          std::cout << "  transfer: degree " << degree << " -> " << coarse_degree << ", setup "
                    << std::setprecision(3) << transfer_timer.wall_time() << " s, coarse mesh dofs "
                    << dof_handler_coarse.n_dofs() << std::endl;

          VectorType u_coarse, coarse;
          op_coarse.initialize_dof_vector(u_coarse);
          op_coarse.initialize_dof_vector(coarse);

          // the norm of one application to zero
          const auto print_transfer = [&](const std::string               &name,
                                          const std::pair<double, double> &t,
                                          const VectorType                &vec)
          {
            std::cout << "  " << name << ": time min " << std::setprecision(4) << 1e3 * t.first
                      << " ms, median " << 1e3 * t.second << " ms" << std::endl
                      << "  " << name << ": " << 1e-9 * n_mesh_dofs / t.first
                      << " GDoFs/s (mesh), " << t.first / l.first
                      << " x the time of the linearized operator" << std::endl
                      << "  " << name << ": norm " << std::scientific << std::setprecision(8)
                      << vec.l2_norm() << std::defaultfloat << std::endl;
          };

          const auto i = time([&]() { transfer.interpolate(u_coarse, u); });
          print_transfer("interpolate", i, u_coarse);

          const auto p = time([&]() { transfer.prolongate_and_add(result, u_coarse); });
          result = 0.;
          transfer.prolongate_and_add(result, u_coarse);
          print_transfer("prolongate", p, result);

          const auto r = time([&]() { transfer.restrict_and_add(coarse, u); });
          coarse = 0.;
          transfer.restrict_and_add(coarse, u);
          print_transfer("restrict", r, coarse);
        }
    }
  else if (affine)
    std::cout << "  operator: stored data only with n_q_points = "
              << Portable::default_tet_n_q_points<static_cast<int>(degree)> << std::endl;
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



template <typename Material, bool with_points = false>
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
  if constexpr (with_points)
    {
      if (geometry == "points")
        return run_layout<Material, false>(
          material_name, layout, degree, nq, n_elements, n_repetitions);
    }
  std::cerr << "geometry must be affine or (linear, svk, ogden) points" << std::endl;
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
                   " [material linear|svk|svk0|ogden|ogden0|ogden2..ogden5 (default svk)]"
                   " [n_q_points]"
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

  using Level = Portable::OgdenLinearization;
  const auto run = [&](const auto &type, const bool with_points)
  {
    using Material = std::decay_t<decltype(*type)>;
    if (with_points)
      return run_geometry<Material, true>(
        material, geometry, layout, degree, nq, n_elements, n_repetitions);
    return run_geometry<Material, false>(
      material, geometry, layout, degree, nq, n_elements, n_repetitions);
  };
  if (material == "linear")
    return run(static_cast<MaterialLinear *>(nullptr), true);
  if (material == "svk")
    return run(static_cast<MaterialSvk *>(nullptr), true);
  if (material == "svk0")
    return run(static_cast<Level0<MaterialSvk> *>(nullptr), false);
  if (material == "ogden")
    return run(static_cast<MaterialOgden *>(nullptr), true);
  if (material == "ogden0")
    return run(static_cast<Level0<MaterialOgden> *>(nullptr), false);
  if (material == "ogden2")
    return run(static_cast<MaterialOgdenLevel<Level::eigenvectors> *>(nullptr), false);
  if (material == "ogden3")
    return run(static_cast<MaterialOgdenLevel<Level::stretches> *>(nullptr), false);
  if (material == "ogden4")
    return run(static_cast<MaterialOgdenLevel<Level::stress_coefficients> *>(nullptr), false);
  if (material == "ogden5")
    return run(static_cast<MaterialOgdenLevel<Level::folded> *>(nullptr), false);
  std::cerr << "material must be linear, svk, svk0, ogden, ogden0 or ogden2 .. ogden5"
            << std::endl;
  return 1;
}
