// Timing of the Raviart-Thomas operator factor_mass (u, v) + (grad u, grad v)
// with SIPG face terms: the hand-written kernels of draft PR #37
// (pr37_kernels.h) against vmult_abstracted() (the kernels from the
// tensor-product primitives). FE_RaviartThomasNodal(degree), degree + 2 Gauss
// points per direction, 3D, one rank, one mesh per program run.
//
// The mesh is a box of 2^k cubes (k = 3 refinements + 0, 1 or 2 directions
// split once more), sheared (affine); homogeneous Dirichlet conditions (weak)
// on the whole boundary, so both variants compute every face. Times are after
// warm-up; |A_abstracted src - A_pr37 src| / |A_pr37 src| checks that the two
// agree.
//
// The #37 kernels index in 32-bit int: past n_cells * 6 * (degree+2)^3 or the
// face arrays' size > INT_MAX they read wrong data, so they are skipped there.
//
//   ./program degree [n_dofs (default 1e7)] [n_repetitions (default 20)]
//             [number d|f (default d)]

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/mapping_q.h>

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
#include <type_traits>
#include <vector>

#include "operators/portable_momentum_operator_rt.h"
#include "pr37_kernels.h"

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



// the operator plus the face arrays and face mask of the #37 kernels
template <int dim, typename Number>
class OperatorPR37 : public Portable::RT::RaviartThomasOperatorBase<dim, Number>
{
public:
  using Base       = Portable::RT::RaviartThomasOperatorBase<dim, Number>;
  using VectorType = typename Base::VectorType;

  template <typename OtherNumber>
  void
  reinit(const Mapping<dim>                   &mapping,
         const DoFHandler<dim>                &dof_handler,
         const AffineConstraints<OtherNumber> &constraints,
         const Quadrature<1>                  &quadrature)
  {
    Base::reinit(mapping, dof_handler, constraints, quadrature);

    // every boundary face is Dirichlet: no face is skipped
    for (const auto &cell : dof_handler.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        AssertThrow(!cell->at_boundary(f) || cell->face(f)->boundary_id() != 0,
                    ExcMessage("the #37 comparison needs Dirichlet on the whole boundary"));
    all_faces = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>("all_faces",
                                                                                  2 * dim,
                                                                                  this->n_cells);

    const unsigned int n_q_face = Utilities::pow(quadrature.size(), dim - 1);
    face_values                 = Kokkos::View<Number ****, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("face_values_pr37", Kokkos::WithoutInitializing),
      n_q_face,
      2 * dim,
      dim,
      this->n_cells);
    face_normal_derivatives = Kokkos::View<Number ****, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("face_normal_derivatives_pr37", Kokkos::WithoutInitializing),
      n_q_face,
      2 * dim,
      dim,
      this->n_cells);
  }

  // largest index the #37 kernels form in int
  double
  max_index() const
  {
    const double n_q = this->quadrature->size();
    return std::max(this->n_cells * (dim * (dim + 1) / 2) * std::pow(n_q, dim),
                    double(face_values.size()));
  }

  void
  vmult_pr37(VectorType       &dst,
             const VectorType &src,
             const Number      factor_mass,
             const Number      factor_laplace) const
  {
    constexpr bool is_serial =
      std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
    const unsigned int batch   = numbers::invalid_unsigned_int;
    const unsigned int blocks  = numbers::invalid_unsigned_int;
    const unsigned int threads = is_serial ? 1u : numbers::invalid_unsigned_int;

    dst = Number(0);
    src.update_ghost_values();
    const DeviceVector<Number> src_device(src.get_values(), src.locally_owned_size());
    const DeviceVector<Number> dst_device(dst.get_values(), dst.locally_owned_size());

    const auto run = [&](const auto n_t_constant)
    {
      constexpr int n_t = decltype(n_t_constant)::value;
      constexpr int n_q = n_t + 1;
      using namespace Portable::RT::PR37;

      compute_cell<dim, n_t, n_q, Number>(this->shape_values,
                                          this->shape_info[0].shape_gradients_collocation,
                                          this->geometric_tensor_mass,
                                          this->geometric_tensor_stiffness,
                                          src_device,
                                          dst_device,
                                          this->interpolate_quad_to_boundary,
                                          face_values,
                                          face_normal_derivatives,
                                          this->dof_indices_per_cell,
                                          all_faces,
                                          this->n_cells,
                                          true,
                                          factor_mass,
                                          factor_laplace,
                                          batch,
                                          blocks,
                                          threads);
      compute_inner_faces<dim, n_t, n_q, Number>(this->shape_info[0].shape_gradients_collocation,
                                                 this->cell_piola,
                                                 this->jacobians_times_normal_inner_face,
                                                 this->jxw_inner_face,
                                                 this->penalty_parameters_inner_face,
                                                 face_values,
                                                 face_normal_derivatives,
                                                 this->face_info[0],
                                                 this->face_info_cpu[0].size(),
                                                 factor_laplace,
                                                 batch,
                                                 blocks,
                                                 threads);
      compute_boundary_faces<dim, n_t, n_q, Number>(this->shape_info[0].shape_gradients_collocation,
                                                    this->cell_piola,
                                                    this->jacobians_times_normal_boundary_face,
                                                    this->jxw_boundary_face,
                                                    this->penalty_parameters_boundary_face,
                                                    face_values,
                                                    face_normal_derivatives,
                                                    this->face_info[1],
                                                    this->face_info_cpu[1].size(),
                                                    factor_laplace,
                                                    batch,
                                                    blocks,
                                                    threads);
      distribute_face_to_global<dim, n_t, n_q, Number>(this->shape_values,
                                                       this->interpolate_quad_to_boundary,
                                                       face_values,
                                                       face_normal_derivatives,
                                                       this->dof_indices_per_cell,
                                                       all_faces,
                                                       dst_device,
                                                       this->n_cells,
                                                       batch,
                                                       blocks,
                                                       threads);
    };

    switch (this->shape_info[0].fe_degree)
      {
        case 2:
          run(std::integral_constant<int, 2>());
          break;
        case 3:
          run(std::integral_constant<int, 3>());
          break;
        case 4:
          run(std::integral_constant<int, 4>());
          break;
        case 5:
          run(std::integral_constant<int, 5>());
          break;
        default:
          AssertThrow(false, ExcNotImplemented());
      }

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();
  }

private:
  Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> all_faces;
  Kokkos::View<Number ****, MemorySpace::Default::kokkos_space>     face_values;
  Kokkos::View<Number ****, MemorySpace::Default::kokkos_space>     face_normal_derivatives;
};



template <typename Number>
int
run(const unsigned int degree, const double target_n_dofs, const int n_repetitions)
{
  constexpr int dim        = 3;
  using VectorType         = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
  const Number factor_mass = 2.5, factor_laplace = 0.7;

  const MPI_Comm comm = MPI_COMM_WORLD;
  AssertThrow(Utilities::MPI::n_mpi_processes(comm) == 1, ExcMessage("one rank only"));

  // 2^k cells with about 3 (degree+1)^3 dofs each
  const double              cells = target_n_dofs / (dim * std::pow(degree + 1., dim));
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
      return Point<dim>(p[0] + 0.30 * p[1] + 0.10 * p[2],
                        p[1] + 0.15 * p[0] + 0.20 * p[2],
                        p[2] + 0.05 * p[0] + 0.25 * p[1]);
    },
    tria);
  for (const auto &cell : tria.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      if (cell->at_boundary(f))
        cell->face(f)->set_boundary_id(1);

  const FE_RaviartThomasNodal<dim> fe(degree);
  const MappingQ<dim>              mapping(1);
  DoFHandler<dim>                  dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const QGauss<1> quadrature(degree + 2);

  AffineConstraints<Number> constraints;
  constraints.close();

  const double              memory_before = device_memory_used();
  OperatorPR37<dim, Number> op;
  op.reinit(mapping, dof_handler, constraints, quadrature);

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
  const double setup_time   = setup_timer.wall_time();
  const double memory_after = device_memory_used();

  const bool pr37_overflows = op.max_index() > static_cast<double>(INT_MAX);

  const types::global_dof_index n_dofs = dof_handler.n_dofs();
  std::cout << "degree=" << degree << " n_q_points_1d=" << degree + 2
            << " number=" << (std::is_same_v<Number, double> ? "double" : "float")
            << " cells=" << tria.n_global_active_cells() << " (" << repetitions[0] << "x"
            << repetitions[1] << "x" << repetitions[2] << ", " << n_refinements
            << " refinements) dofs=" << n_dofs << std::endl
            << "  setup " << std::setprecision(3) << setup_time
            << " s, device memory: " << memory_after << " GiB, of which operator + vectors "
            << memory_after - memory_before << " GiB ("
            << (memory_after - memory_before) * (1u << 30) / n_dofs
            << " bytes/dof, incl. the #37 face arrays)" << std::endl;

  struct Variant
  {
    std::string           name;
    std::function<void()> vmult;
  };
  std::vector<Variant> variants;
  if (pr37_overflows)
    std::cout << "  vmult_pr37       skipped: 32-bit indices of the #37 kernels overflow at"
              << " this size" << std::endl;
  else
    variants.push_back(
      {"vmult_pr37", [&]() { op.vmult_pr37(dst, src, factor_mass, factor_laplace); }});
  variants.push_back(
    {"vmult_abstracted", [&]() { op.vmult_abstracted(dst, src, factor_mass, factor_laplace); }});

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
          Timer timer;
          vmult();
          Kokkos::fence();
          times.push_back(timer.wall_time());
        }
      std::sort(times.begin(), times.end());
      const double t_min    = times.front();
      const double t_median = times[times.size() / 2];

      std::cout << "  " << std::left << std::setw(16) << name << std::right << " median "
                << std::setw(9) << std::setprecision(4) << 1e3 * t_median << " ms, min "
                << std::setw(9) << 1e3 * t_min << " ms, " << std::setw(7) << std::setprecision(4)
                << 1e-9 * n_dofs / t_median << " GDoF/s (median)";

      // the #37 kernels are the reference
      if (name == "vmult_pr37")
        {
          dst_ref        = dst;
          reference_norm = dst_ref.l2_norm();
        }
      else if (reference_norm > 0.)
        {
          dst -= dst_ref;
          std::cout << ", rel. difference " << std::scientific << std::setprecision(2)
                    << dst.l2_norm() / reference_norm << std::defaultfloat;
        }
      std::cout << std::endl;
    }
  std::cout << std::endl;

  return 0;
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

  if (degree < 1 || degree > 4)
    {
      std::cerr << "degree must be in [1, 4]" << std::endl;
      return 1;
    }
  if (number == "d")
    return run<double>(degree, n_dofs, n_repetitions);
  else if (number == "f")
    return run<float>(degree, n_dofs, n_repetitions);

  std::cerr << "number must be d or f" << std::endl;
  return 1;
}
