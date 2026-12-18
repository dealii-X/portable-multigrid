// Timing of Portable::LaplaceOperatorDG::vmult() (hand-written BK3::DG
// kernels) against vmult_abstracted() (the same four kernels built from the
// Custom::Parallel tensor-product primitives). SIPG, FE_DGQ(degree), degree + 1
// Gauss points per direction, 3D, one mesh per program run.
//
// The mesh is a box of 2^k cubes (k = 3 refinements + 0, 1 or 2 directions
// split once more), deformed; homogeneous Dirichlet conditions (weak) on the
// boundary. Times are the maximum over the ranks, after warm-up;
// |A_abstracted src - A src| / |A src| checks that the two agree, |A src|
// compares program versions. With more than one rank also the ghost exchange
// and the computation of vmult() alone.
//
// The old cell kernel computes the offset into the geometry tensor in 32-bit
// int: past n_cells * dim(dim+1)/2 * (degree+1)^3 > INT_MAX it reads wrong
// data, so vmult() is skipped there (and the difference is not printed).
//
//   ./program degree [n_dofs (default 1e7)] [n_repetitions (default 20)]
//             [number d|f (default d)]

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#ifdef KOKKOS_ENABLE_CUDA
#  include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "operators/portable_laplace_operator_dg.h"

using namespace dealii;



// device memory in use on this rank, in GiB (0 without CUDA)
double
device_memory_used()
{
#ifdef KOKKOS_ENABLE_CUDA
  std::size_t free = 0, total = 0;
  cudaMemGetInfo(&free, &total);
  return (total - free) / double(1u << 30);
#else
  return 0.;
#endif
}



template <int degree, typename Number>
int
run(const double target_n_dofs, const int n_repetitions)
{
  constexpr int dim = 3;
  using Operator    = Portable::LaplaceOperatorDG<dim, degree, degree + 1, Number>;
  using VectorType  = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

  const MPI_Comm     comm = MPI_COMM_WORLD;
  ConditionalOStream pcout(std::cout, Utilities::MPI::this_mpi_process(comm) == 0);

  // 2^k cells with (degree+1)^3 dofs each
  const double              cells = target_n_dofs / std::pow(degree + 1., dim);
  const int                 k     = std::max(3, static_cast<int>(std::round(std::log2(cells))));
  const int                 n_refinements = k / 3;
  std::vector<unsigned int> repetitions(dim, 1);
  for (int d = 0; d < k % 3; ++d)
    repetitions[d] = 2;

  Timer setup_timer;

  parallel::distributed::Triangulation<dim> tria(comm);
  GridGenerator::subdivided_hyper_rectangle(
    tria, repetitions, Point<dim>(), Point<dim>(repetitions[0], repetitions[1], repetitions[2]));
  tria.refine_global(n_refinements);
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

  const FE_DGQ<dim>    fe(degree);
  const MappingQ1<dim> mapping;
  DoFHandler<dim>      dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  // weak boundary conditions: no constraints
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);
  AffineConstraints<Number> constraints(dof_handler.locally_owned_dofs(), locally_relevant_dofs);
  constraints.close();

  const double   memory_before = device_memory_used();
  const Operator op(mapping, dof_handler, constraints, false);

  VectorType src, dst, dst_ref;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_ref);
  {
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(src.get_partitioner());
    for (unsigned int i = 0; i < host.locally_owned_size(); ++i)
      host.local_element(i) = std::sin(0.001 * (host.get_partitioner()->local_to_global(i)));
    src.import_elements(host, VectorOperation::insert);
  }
  Kokkos::fence();
  const double setup_time    = setup_timer.wall_time();
  const double memory_after  = device_memory_used();
  const double memory_op_max = Utilities::MPI::max(memory_after - memory_before, comm);
  const double memory_max    = Utilities::MPI::max(memory_after, comm);

  // cells per rank (owned, ghost, artificial): bound of what the old cell
  // kernel indexes
  const double max_cells = Utilities::MPI::max(static_cast<double>(tria.n_active_cells()), comm);
  const bool   old_kernel_overflows =
    max_cells * (dim * (dim + 1) / 2) * std::pow(degree + 1., dim) > static_cast<double>(INT_MAX);

  const types::global_dof_index n_dofs = dof_handler.n_dofs();
  pcout << "degree=" << degree << " n_q_points_1d=" << degree + 1
        << " number=" << (std::is_same_v<Number, double> ? "double" : "float")
        << " ranks=" << Utilities::MPI::n_mpi_processes(comm)
        << " cells=" << tria.n_global_active_cells() << " (" << repetitions[0] << "x"
        << repetitions[1] << "x" << repetitions[2] << ", " << n_refinements
        << " refinements) dofs=" << n_dofs << std::endl
        << "  setup " << std::setprecision(3) << setup_time << " s, device memory per rank: max "
        << memory_max << " GiB, of which operator + vectors " << memory_op_max << " GiB ("
        << memory_op_max * (1u << 30) / (n_dofs / double(Utilities::MPI::n_mpi_processes(comm)))
        << " bytes/dof)" << std::endl;

  struct Variant
  {
    std::string           name;
    std::function<void()> vmult;
  };
  std::vector<Variant> variants;
  if (old_kernel_overflows)
    pcout << "  vmult            skipped: the 32-bit geometry offset of the old cell kernel"
          << " overflows at this size" << std::endl;
  else
    variants.push_back({"vmult", [&]() { op.vmult(dst, src); }});
  variants.push_back({"vmult_abstracted", [&]() { op.vmult_abstracted(dst, src); }});
  if (!old_kernel_overflows && Utilities::MPI::n_mpi_processes(comm) > 1)
    {
      variants.push_back({"exchange only", [&]() { op.vmult_dummy(dst, src, true, false); }});
      variants.push_back({"compute only", [&]() { op.vmult_dummy(dst, src, false, true); }});
    }

  double reference_norm = 0.;
  for (const auto &[name, vmult] : variants)
    {
      for (int r = 0; r < 2; ++r)
        vmult();
      Kokkos::fence();

      std::vector<double> times;
      for (int r = 0; r < n_repetitions; ++r)
        {
          Kokkos::fence();
          MPI_Barrier(comm);
          Timer timer;
          vmult();
          Kokkos::fence();
          times.push_back(Utilities::MPI::max(timer.wall_time(), comm));
        }
      std::sort(times.begin(), times.end());
      const double t_min    = times.front();
      const double t_median = times[times.size() / 2];

      pcout << "  " << std::left << std::setw(16) << name << std::right << " median "
            << std::setw(9) << std::setprecision(4) << 1e3 * t_median << " ms, min " << std::setw(9)
            << 1e3 * t_min << " ms, " << std::setw(7) << std::setprecision(4)
            << 1e-9 * n_dofs / t_median << " GDoF/s (median)";

      // the old vmult() is the reference
      if (name == "vmult")
        {
          dst_ref        = dst;
          reference_norm = dst_ref.l2_norm();
          pcout << ", |A src| " << std::scientific << std::setprecision(12) << reference_norm
                << std::defaultfloat;
        }
      else if (name == "vmult_abstracted" && reference_norm > 0.)
        {
          dst -= dst_ref;
          pcout << ", rel. difference " << std::scientific << std::setprecision(2)
                << dst.l2_norm() / reference_norm << std::defaultfloat;
        }
      pcout << std::endl;
    }
  pcout << std::endl;

  return 0;
}



template <typename Number>
int
run(const int degree, const double n_dofs, const int n_repetitions)
{
  switch (degree)
    {
      case 1:
        return run<1, Number>(n_dofs, n_repetitions);
      case 2:
        return run<2, Number>(n_dofs, n_repetitions);
      case 3:
        return run<3, Number>(n_dofs, n_repetitions);
      case 4:
        return run<4, Number>(n_dofs, n_repetitions);
      default:
        std::cerr << "degree must be in [1, 4]" << std::endl;
        return 1;
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  if (argc < 2)
    {
      std::cerr << "usage: " << argv[0]
                << " degree [n_dofs (default 1e7)] [n_repetitions (default 20)]"
                << " [number d|f (default d)]" << std::endl;
      return 1;
    }

  const int         degree        = std::atoi(argv[1]);
  const double      n_dofs        = (argc > 2) ? std::atof(argv[2]) : 1e7;
  const int         n_repetitions = (argc > 3) ? std::atoi(argv[3]) : 20;
  const std::string number        = (argc > 4) ? argv[4] : "d";

  if (number == "d")
    return run<double>(degree, n_dofs, n_repetitions);
  else if (number == "f")
    return run<float>(degree, n_dofs, n_repetitions);

  std::cerr << "number must be d or f" << std::endl;
  return 1;
}
