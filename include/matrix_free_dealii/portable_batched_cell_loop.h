// Copy of Portable::internal::batched::cell_loop() and its launch rules from the deal.II branch
// portable-batched-cell-loop (include/deal.II/matrix_free/
// portable_matrix_free.templates.h), in namespace Copy, so that it does not depend on
// the version of the installed deal.II. Difference to the branch: cell_loop()
// exchanges the ghost values, as MatrixFree::cell_loop() does, and takes
// CellLoopData in place of the MatrixFree object. Keep the rest in sync with
// the branch.

#ifndef matrix_free_dealii_portable_batched_cell_loop_h
#define matrix_free_dealii_portable_batched_cell_loop_h

#include <deal.II/base/config.h>

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/base/partitioner.h>

#include <deal.II/matrix_free/portable_matrix_free.h>
#include <deal.II/matrix_free/portable_matrix_free.templates.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "matrix_free_dealii/portable_batched_evaluation_kernels.h"
#include "matrix_free_dealii/portable_constrained_dof.h"

namespace Copy
{
  namespace Portable
  {
    namespace internal
    {
      using namespace dealii;

      namespace batched
      {
        /**
         * What cell_loop() reads of a MatrixFree object, which is not needed
         * after make_cell_loop_data().
         */
        template <int dim, typename Number>
        struct CellLoopData
        {
          /** One entry per color, without local_to_global. */
          std::vector<PrecomputedData<dim, Number>>          colors;
          std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;
          bool overlap_communication_computation = false;
        };



        /**
         * The CellLoopData of the first DoFHandler of @p matrix_free: shares
         * its geometry, shape and constraint data, copies its DoF indices to
         * DoFIndices.
         */
        template <int dim, typename Number>
        CellLoopData<dim, Number>
        make_cell_loop_data(const MatrixFree<dim, Number> &matrix_free)
        {
          using ExecutionSpace =
            MemorySpace::Default::kokkos_space::execution_space;

          CellLoopData<dim, Number> result;
          result.partitioner = matrix_free.get_vector_partitioner();
          result.overlap_communication_computation =
            matrix_free.use_overlap_communication_computation();

          const unsigned int n_colors = matrix_free.get_colored_graph().size();
          for (unsigned int color = 0; color < n_colors; ++color)
            {
              auto              data            = matrix_free.get_data(color);
              const auto        local_to_global = data.local_to_global;
              const std::size_t n_dofs          = local_to_global.extent(0);
              const std::size_t n_cells         = local_to_global.extent(1);

              const DoFIndices dof_indices(
                Kokkos::view_alloc("dof_indices_" + std::to_string(color),
                                   Kokkos::WithoutInitializing),
                n_dofs,
                n_cells);
              Kokkos::parallel_for(
                "make_cell_loop_data",
                Kokkos::RangePolicy<ExecutionSpace>(0, n_dofs * n_cells),
                KOKKOS_LAMBDA(const std::size_t t) {
                  const std::size_t i     = t % n_dofs;
                  const std::size_t cell  = t / n_dofs;
                  const auto        index = local_to_global(i, cell);
                  dof_indices(i, cell)    = is_constrained_dof_index(index) ?
                                              numbers::invalid_unsigned_int :
                                              static_cast<unsigned int>(index);
                });

              data.local_to_global = {};
              result.colors.emplace_back(data, dof_indices);
            }
          Kokkos::fence();
          return result;
        }



        /**
         * Threads of a warp and the largest team of the automatic batch size,
         * see default_batch_size().
         */
        inline constexpr unsigned int warp_size             = 32;
        inline constexpr unsigned int max_threads_per_batch = 128;



        /**
         * Default number of cells per batch for teams of
         * @p n_threads_per_cell threads per cell: the smallest batch that fills
         * the warps best among the teams of @p min_threads to
         * max_threads_per_batch threads, one cell if a cell needs more. Kernels
         * with little work per thread want larger teams (Laplace: 64 threads).
         * Tuned on A100 for the Laplace and elasticity operators of degrees 1
         * to 6.
         */
        inline unsigned int
        default_batch_size(const unsigned int n_threads_per_cell,
                           const unsigned int min_threads = 1)
        {
          unsigned int first_batch =
            (min_threads + n_threads_per_cell - 1) / n_threads_per_cell;
          while (first_batch > 1 &&
                 first_batch * n_threads_per_cell > max_threads_per_batch)
            --first_batch;
          first_batch = std::max(1u, first_batch);

          unsigned int best_batch   = first_batch;
          unsigned int best_threads = first_batch * n_threads_per_cell;
          unsigned int best_lanes =
            (best_threads + warp_size - 1) / warp_size * warp_size;
          for (unsigned int batch = first_batch + 1;
               batch * n_threads_per_cell <= max_threads_per_batch;
               ++batch)
            {
              const unsigned int threads = batch * n_threads_per_cell;
              const unsigned int lanes =
                (threads + warp_size - 1) / warp_size * warp_size;
              // threads / lanes > best_threads / best_lanes
              if (threads * best_lanes > best_threads * lanes)
                {
                  best_batch   = batch;
                  best_threads = threads;
                  best_lanes   = lanes;
                }
            }
          return best_batch;
        }



        /**
         * Number of units that run teams concurrently: streaming
         * multiprocessors on CUDA and HIP, hardware threads otherwise.
         */
        inline int
        n_compute_units(
          const MemorySpace::Default::kokkos_space::execution_space &exec)
        {
          using ExecutionSpace =
            MemorySpace::Default::kokkos_space::execution_space;
  #if defined(KOKKOS_ENABLE_CUDA)
          if constexpr (std::is_same_v<ExecutionSpace, Kokkos::Cuda>)
            return exec.cuda_device_prop().multiProcessorCount;
  #endif
  #if defined(KOKKOS_ENABLE_HIP)
          if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>)
            return exec.hip_device_prop().multiProcessorCount;
  #endif
          return std::max(1, static_cast<int>(exec.concurrency()));
        }



        /**
         * Team scratch memory in bytes needed by SharedData::reinit() of all
         * dof handlers for batches of @p batch_size cells.
         */
        template <int dim, typename Number>
        std::size_t
        shmem_size(
          const unsigned int                       n_q_points_per_cell,
          const int                                batch_size,
          const unsigned int                       n_dof_handler,
          const Kokkos::Array<PrecomputedData<dim, Number>, n_max_dof_handlers>
            &precomputed_data)
        {
          std::size_t result = 0;
          for (unsigned int d = 0; d < n_dof_handler; ++d)
            result += SharedData<dim, Number>::shmem_size(n_q_points_per_cell,
                                                          batch_size,
                                                          precomputed_data[d]);
          return result;
        }



        /**
         * Number of cells per batch. If @p requested_batch_size is not given,
         * default_batch_size() for one thread per line of quadrature points.
         * In both cases the batch size is reduced until the team scratch memory
         * fits the limit of the backend.
         */
        template <int dim, typename Number>
        int
        compute_batch_size(
          const unsigned int                       n_q_points_per_cell,
          const unsigned int                       n_dof_handler,
          const Kokkos::Array<PrecomputedData<dim, Number>, n_max_dof_handlers>
            &precomputed_data,
          const unsigned int requested_batch_size = numbers::invalid_unsigned_int)
        {
          unsigned int n_q_points_1d = 1;
          while (Utilities::pow(n_q_points_1d, dim) < n_q_points_per_cell)
            ++n_q_points_1d;

          int batch_size =
            (requested_batch_size == numbers::invalid_unsigned_int) ?
              static_cast<int>(
                default_batch_size(n_q_points_per_cell / n_q_points_1d)) :
              static_cast<int>(requested_batch_size);
          batch_size = std::max(1, batch_size);

          const std::size_t scratch_size_max =
            Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::
                                 execution_space>::scratch_size_max(0);
          while (batch_size > 1 &&
                 shmem_size<dim, Number>(n_q_points_per_cell,
                                         batch_size,
                                         n_dof_handler,
                                         precomputed_data) > scratch_size_max)
            --batch_size;

          return batch_size;
        }



        /**
         * Team policy for a batched loop over the cells of one color, in which
         * each team handles the batches league_rank(), league_rank() +
         * league_size(), ... The team size is one thread per line of
         * quadrature points of a batch unless @p requested_team_size is given,
         * limited by what the backend allows. There is one team per batch as
         * long as these are at most two teams per compute unit, and half as
         * many teams as batches otherwise.
         */
        template <int dim, typename Number, typename Functor>
        Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>
        make_team_policy(
          const MemorySpace::Default::kokkos_space::execution_space &exec,
          const Functor                                             &functor,
          const unsigned int                       n_q_points_per_cell,
          const int                                batch_size,
          const unsigned int                       n_dof_handler,
          const Kokkos::Array<PrecomputedData<dim, Number>, n_max_dof_handlers>
            &precomputed_data,
          const unsigned int requested_team_size = numbers::invalid_unsigned_int)
        {
          using TeamPolicy = Kokkos::TeamPolicy<
            MemorySpace::Default::kokkos_space::execution_space>;

          const std::size_t scratch_size = shmem_size<dim, Number>(
            n_q_points_per_cell, batch_size, n_dof_handler, precomputed_data);

          unsigned int n_q_points_1d = 1;
          while (Utilities::pow(n_q_points_1d, dim) < n_q_points_per_cell)
            ++n_q_points_1d;

          TeamPolicy probe(exec, 1, Kokkos::AUTO);
          probe.set_scratch_size(0, Kokkos::PerTeam(scratch_size));
          const int team_size_max =
            probe.team_size_max(functor, Kokkos::ParallelForTag());
          const int team_size = std::max(
            1,
            std::min((requested_team_size == numbers::invalid_unsigned_int) ?
                       static_cast<int>(n_q_points_per_cell / n_q_points_1d) *
                         batch_size :
                       static_cast<int>(requested_team_size),
                     team_size_max));

          const int n_batches =
            (precomputed_data[0].n_cells + batch_size - 1) / batch_size;
          const int league_size =
            std::max(1,
                     (n_batches <= 2 * n_compute_units(exec)) ? n_batches :
                                                                n_batches / 2);

          TeamPolicy team_policy(exec, league_size, team_size);
          team_policy.set_scratch_size(0, Kokkos::PerTeam(scratch_size));
          return team_policy;
        }



        /**
         * Functor of the team loop of a batched cell loop over the cells of
         * one color. A team sets up its shared memory once and then calls
         * @p func for the batches league_rank(), league_rank() +
         * league_size(), ... of @p batch_size cells, the last batch of the
         * color possibly being shorter.
         *
         * @p func needs to define
         * \code
         * DEAL_II_HOST_DEVICE void
         * operator()(const BatchedData<dim, Number> *data,
         *            const DeviceVector<Number>     &src,
         *            DeviceVector<Number>           &dst) const;
         * static const unsigned int n_q_points;
         * \endcode
         * and must return with the team synchronized, as it is after
         * FEEvaluation::distribute_local_to_global().
         */
        template <int dim, typename Number, typename Functor>
        struct ApplyKernel
        {
          using TeamHandle = Kokkos::TeamPolicy<
            MemorySpace::Default::kokkos_space::execution_space>::member_type;

          DEAL_II_HOST_DEVICE void
          operator()(const TeamHandle &team_member) const
          {
            Kokkos::Array<SharedData<dim, Number>, n_max_dof_handlers>
              shared_data;
            reinit_shared_data(
              team_member,
              shared_data,
              std::make_index_sequence<n_max_dof_handlers>());
            // reinit() stages the shape data without a trailing barrier
            team_member.team_barrier();

            const int n_cells = precomputed_data[0].n_cells;
            for (int batch = team_member.league_rank();
                 batch * batch_size < n_cells;
                 batch += team_member.league_size())
              {
                // The cells of the batch, numbered within the current color
                const int                    first = batch * batch_size;
                const Kokkos::pair<int, int> cell_range(
                  first,
                  (first + batch_size < n_cells) ? first + batch_size : n_cells);

                const BatchedData<dim, Number> data{team_member,
                                                    Functor::n_q_points,
                                                    n_dof_handler,
                                                    cell_range,
                                                    precomputed_data,
                                                    shared_data};

                DeviceVector<Number> nonconstdst = dst;
                func(&data, src, nonconstdst);
              }
          }

          // compile-time indices only: indexing shared_data at run time
          // puts the whole array on the stack (1 kB of local memory per
          // thread). Entry 0 unconditionally: under a run-time condition nvcc
          // loses the shared address space of its Views (generic LD/ST).
          template <std::size_t... d>
          DEAL_II_HOST_DEVICE void
          reinit_shared_data(
            const TeamHandle &team_member,
            Kokkos::Array<SharedData<dim, Number>, n_max_dof_handlers>
              &shared_data,
            std::index_sequence<d...>) const
          {
            Assert(n_dof_handler > 0, ExcInternalError());
            ((d == 0 || d < n_dof_handler ?
                shared_data[d].reinit(team_member,
                                      Functor::n_q_points,
                                      batch_size,
                                      precomputed_data[d]) :
                void()),
             ...);
          }

          Functor            func;
          const unsigned int n_dof_handler;
          const Kokkos::Array<PrecomputedData<dim, Number>, n_max_dof_handlers>
            precomputed_data;
          const int                  batch_size;
          const DeviceVector<Number> src;
          const DeviceVector<Number> dst;
        };



        /**
         * Batched counterpart of MatrixFree::cell_loop() for the DoFHandler
         * of @p cell_loop_data: apply @p func, as described in ApplyKernel, to batches of cells with the launch parameters of
         * compute_batch_size() and make_team_policy(). As in
         * MatrixFree::cell_loop(), the ghost values of @p src are updated
         * before and the contributions to ghost entries of @p dst are sent to
         * their owners after the loop, overlapped with the computation if
         * the MatrixFree object of @p cell_loop_data was set up for it.
         */
        template <int dim, typename Number, typename Functor>
        void
        cell_loop(
          const CellLoopData<dim, Number> &cell_loop_data,
          const Functor                   &func,
          const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>
                                                                           &src,
          LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &dst,
          const unsigned int requested_batch_size = numbers::invalid_unsigned_int,
          const unsigned int requested_team_size  = numbers::invalid_unsigned_int)
        {
          const unsigned int n_dof_handler = 1;
          const unsigned int n_colors      = cell_loop_data.colors.size();

          MemorySpace::Default::kokkos_space::execution_space exec;

          Kokkos::Array<PrecomputedData<dim, Number>, n_max_dof_handlers>
            colored_data;

          // helper to process one color
          auto do_color = [&](const unsigned int color) {
            if (color >= n_colors)
              return;

            colored_data[0] = cell_loop_data.colors[color];
            if (colored_data[0].n_cells == 0)
              return;

            const int batch_size =
              compute_batch_size<dim, Number>(Functor::n_q_points,
                                              n_dof_handler,
                                              colored_data,
                                              requested_batch_size);

            const ApplyKernel<dim, Number, Functor> apply_kernel{
              func,
              n_dof_handler,
              colored_data,
              batch_size,
              DeviceVector<Number>(src.get_values(), src.locally_owned_size()),
              DeviceVector<Number>(dst.get_values(), dst.locally_owned_size())};

            Kokkos::parallel_for(
              "Copy::MatrixFree::batched_cell_loop color " +
                std::to_string(color),
              make_team_policy<dim, Number>(exec,
                                            apply_kernel,
                                            Functor::n_q_points,
                                            batch_size,
                                            n_dof_handler,
                                            colored_data,
                                            requested_team_size),
              apply_kernel);
          };

          if (cell_loop_data.partitioner == nullptr)
            {
              for (unsigned int color = 0; color < n_colors; ++color)
                do_color(color);
              exec.fence();
            }
          else if (cell_loop_data.overlap_communication_computation)
            {
              // as in MatrixFree::distributed_cell_loop(): the cells of
              // colors 0 and 2 touch no ghost entries
              src.update_ghost_values_start(0);
              do_color(0);
              src.update_ghost_values_finish();

              do_color(1);
              // no MPI communication of dst before the kernel is done
              exec.fence();

              dst.compress_start(0, VectorOperation::add);
              do_color(2);
              dst.compress_finish(VectorOperation::add);

              src.zero_out_ghost_values();
            }
          else
            {
              src.update_ghost_values();

              for (unsigned int color = 0; color < n_colors; ++color)
                do_color(color);

              exec.fence();
              dst.compress(VectorOperation::add);

              src.zero_out_ghost_values();
            }
        }
      } // namespace batched
    } // namespace internal
  }   // namespace Portable
} // namespace Copy

#endif
