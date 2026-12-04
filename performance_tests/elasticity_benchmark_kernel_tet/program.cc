// The linear elasticity kernel for tetrahedra of the dealii-X benchmarks
// (kernels/elasticity_benchmark_kernel_tet.h) on its own, as the baseline
// for tetrahedral elasticity operators: element-local vectors, no
// gather/scatter, 10 geometry values per quadrature point. The data are
// those of the benchmark driver
// (src/kokkos/kokkosTetrahedronLinearElasticityBenchmark.cc), so the check
// value is the one the benchmark prints, up to rounding.
//
//   ./program degree [n_elements (default 2^16)] [n_repetitions (default 10)]
//             [n_teams (default: the benchmark's)]
//
// 14, 35, 59 quadrature points for degree 1, 2, 3. Timings after one warm-up
// run; min as in the benchmark, and the median. DoFs are element DoFs,
// (degree + 1) (degree + 2) (degree + 3) / 2 per element.

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "kernels/elasticity_benchmark_kernel_tet.h"

using Number = double;



template <unsigned int nm, unsigned int nq>
int
run(const std::size_t nelmt, const int n_repetitions, const unsigned int requested_teams)
{
  using Kernel                 = Benchmark::LinearElasticityTetKernel<Number, nm, nq>;
  constexpr unsigned int ncomp = Kernel::ncomp;

  const Number lambda = 1.;
  const Number mu     = 1.;

  std::vector<Number> dbasis0(nm * nq), dbasis1(nm * nq), dbasis2(nm * nq);
  for (unsigned int i = 0; i < nm; ++i)
    for (unsigned int q = 0; q < nq; ++q)
      {
        dbasis0[i * nq + q] = std::sin(i * nq + q);
        dbasis1[i * nq + q] = std::cos(i * nq + q);
        dbasis2[i * nq + q] = std::sin(i * nq + q + 1);
      }

  const Kernel       kernel(nelmt, dbasis0, dbasis1, dbasis2, {lambda, mu});
  const unsigned int n_teams = requested_teams > 0 ? requested_teams : kernel.default_n_teams();

  typename Kernel::View d_G("G", nelmt * 10 * nq);
  typename Kernel::View d_in("in", nelmt * ncomp * nm);
  typename Kernel::View d_out("out", nelmt * ncomp * nm);
  {
    auto G  = Kokkos::create_mirror_view(d_G);
    auto in = Kokkos::create_mirror_view(d_in);
    for (std::size_t i = 0; i < G.size(); ++i)
      G(i) = std::cos(i);
    for (std::size_t i = 0; i < in.size(); ++i)
      in(i) = std::sin(i);
    Kokkos::deep_copy(d_G, G);
    Kokkos::deep_copy(d_in, in);
  }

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

  // norm of the result, as the benchmark's check
  Number sum = 0.;
  Kokkos::parallel_reduce(
    d_out.size(),
    KOKKOS_LAMBDA(const std::size_t i, Number &value) { value += d_out(i) * d_out(i); },
    sum);

  const double n_dofs  = static_cast<double>(ncomp) * nm * nelmt;
  const double n_quads = static_cast<double>(nq) * nelmt;
  const double bytes   = (2. * n_dofs + 10. * n_quads) * sizeof(Number);

  std::cout << "n_shape_functions=" << nm << " n_q_points=" << nq << " elements=" << nelmt
            << " elements/batch=" << Kernel::nelmtPerBatch << " teams=" << n_teams
            << " threads/team=" << Kernel::team_size()
            << " execution space=" << Kokkos::DefaultExecutionSpace::name() << std::endl
            << "  element dofs " << static_cast<std::size_t>(n_dofs) << ", time min "
            << std::setprecision(4) << 1e3 * t_min << " ms, median " << 1e3 * t_median << " ms"
            << std::endl
            << "  " << 1e-9 * n_dofs / t_min << " GDoFs/s, " << 1e-9 * bytes / t_min
            << " GB/s (benchmark's estimate, min time)" << std::endl
            << "  check " << std::scientific << std::setprecision(8) << std::sqrt(sum)
            << std::defaultfloat << std::endl
            << std::endl;
  return 0;
}



int
main(int argc, char *argv[])
{
  Kokkos::ScopeGuard kokkos(argc, argv);

  if (argc < 2)
    {
      std::cerr << "usage: " << argv[0]
                << " degree [n_elements (default 2^16)] [n_repetitions (default 10)]"
                   " [n_teams (default: the benchmark's)]"
                << std::endl;
      return 1;
    }

  const int          degree        = std::atoi(argv[1]);
  const std::size_t  nelmt         = (argc > 2) ? std::atoll(argv[2]) : (1ull << 16);
  const int          n_repetitions = (argc > 3) ? std::atoi(argv[3]) : 10;
  const unsigned int n_teams       = (argc > 4) ? std::atoi(argv[4]) : 0;

  switch (degree)
    {
      case 1:
        return run<4, 14>(nelmt, n_repetitions, n_teams);
      case 2:
        return run<10, 35>(nelmt, n_repetitions, n_teams);
      case 3:
        return run<20, 59>(nelmt, n_repetitions, n_teams);
      default:
        std::cerr << "degree must be in [1, 3]" << std::endl;
        return 1;
    }
}
