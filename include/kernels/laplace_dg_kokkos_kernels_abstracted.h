#ifndef laplace_dg_kokkos_kernels_abstracted_h
#define laplace_dg_kokkos_kernels_abstracted_h

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "kernels/laplace_dg_kokkos_kernels.h"
#include "matrix_free/portable_tensor_product_kernels.h"

DEAL_II_NAMESPACE_OPEN

namespace BK3
{
  namespace DG
  {

    // Gather the dof values of a batch of cells, constrained entries as zero.
    template <int dim, int nm, typename Number>
    DEAL_II_HOST_DEVICE inline void
    read_dof_values(const Custom::Parallel::TeamHandle &team_member,
                    const DoFIndicesView               &dof_indices,
                    const DeviceView<Number>           &vector_in,
                    Number                             *values,
                    const int                           first_cell,
                    const int                           n_cells_in_batch,
                    const int                           thread_id,
                    const int                           block_size)
    {
      constexpr int nm_total = Utilities::pow(nm, dim);

      for (int tid = thread_id; tid < n_cells_in_batch * nm_total; tid += block_size)
        {
          const unsigned int dof_index = dof_indices(tid % nm_total, first_cell + tid / nm_total);

          values[tid] =
            (dof_index == numbers::invalid_unsigned_int) ? Number(0) : vector_in[dof_index];
        }

      team_member.team_barrier();
    }



    // Write (add = false) or add (add = true) the dof values of a batch of
    // cells. DG: every dof belongs to one cell, so no atomics.
    template <int dim, int nm, bool add, typename Number>
    DEAL_II_HOST_DEVICE inline void
    write_dof_values(const Custom::Parallel::TeamHandle &team_member,
                     const DoFIndicesView               &dof_indices,
                     const Number                       *values,
                     const DeviceView<Number>           &vector_out,
                     const int                           first_cell,
                     const int                           n_cells_in_batch,
                     const int                           thread_id,
                     const int                           block_size)
    {
      constexpr int nm_total = Utilities::pow(nm, dim);

      for (int tid = thread_id; tid < n_cells_in_batch * nm_total; tid += block_size)
        {
          const unsigned int dof_index = dof_indices(tid % nm_total, first_cell + tid / nm_total);

          if (dof_index != numbers::invalid_unsigned_int)
            {
              if constexpr (add)
                {
                  vector_out[dof_index] += values[tid];
                }
              else
                {
                  vector_out[dof_index] = values[tid];
                }
            }
        }

      team_member.team_barrier();
    }



    // Interpolation between the cell quadrature points and the quadrature
    // points of all 2*dim faces, values and reference normal derivatives:
    //   transpose = false: cell values -> face values and normal derivatives
    //   transpose = true:  face values and normal derivatives -> cell values,
    //                      summed over the directions (the adjoint)
    // quad_to_boundary: 4 x nq, rows value at x=0, value at x=1, derivative at
    // x=0, derivative at x=1. Face point m enumerates the tangential
    // directions lexicographically. A thread per face point and the line of
    // cell points through it along the direction.
    template <int dim, int nq, bool transpose, typename Number>
    DEAL_II_HOST_DEVICE inline void
    interpolate_faces(
      const Custom::Parallel::TeamHandle                                 &team_member,
      const Number                                                       *quad_to_boundary,
      Number                                                             *values,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> &face_values,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> &face_normal_derivatives,
      const int                                                           first_cell,
      const int                                                           n_cells_in_batch,
      const int                                                           thread_id,
      const int                                                           block_size)
    {
      constexpr int nq_total      = Utilities::pow(nq, dim);
      constexpr int nq_total_face = Utilities::pow(nq, dim - 1);

      if constexpr (!transpose)
        {
          // reads only: all directions in one pass
          for (int tid = thread_id; tid < n_cells_in_batch * nq_total_face; tid += block_size)
            {
              const int e    = tid / nq_total_face;
              const int m    = tid % nq_total_face;
              const int cell = first_cell + e;

              int stride = 1;
              for (int d = 0; d < dim; ++d)
                {
                  const int offset = e * nq_total + (m / stride) * stride * nq + m % stride;

                  Number face_data[4];
                  Custom::Parallel::apply_matrix_vector_product<4, nq, false, false>(
                    quad_to_boundary, values + offset, face_data, stride, 1);

                  face_values(m, 2 * d, cell)                 = face_data[0];
                  face_values(m, 2 * d + 1, cell)             = face_data[1];
                  face_normal_derivatives(m, 2 * d, cell)     = face_data[2];
                  face_normal_derivatives(m, 2 * d + 1, cell) = face_data[3];

                  stride *= nq;
                }
            }

          team_member.team_barrier();
        }
      else
        {
          // the directions add into the same cell points: one pass per
          // direction, the first overwrites
          int stride = 1;
          for (int d = 0; d < dim; ++d)
            {
              for (int tid = thread_id; tid < n_cells_in_batch * nq_total_face; tid += block_size)
                {
                  const int e    = tid / nq_total_face;
                  const int m    = tid % nq_total_face;
                  const int cell = first_cell + e;

                  const int offset = e * nq_total + (m / stride) * stride * nq + m % stride;

                  const Number face_data[4] = {face_values(m, 2 * d, cell),
                                               face_values(m, 2 * d + 1, cell),
                                               face_normal_derivatives(m, 2 * d, cell),
                                               face_normal_derivatives(m, 2 * d + 1, cell)};

                  if (d == 0)
                    {
                      Custom::Parallel::apply_matrix_vector_product<4, nq, true, false>(
                        quad_to_boundary, face_data, values + offset, 1, stride);
                    }
                  else
                    {
                      Custom::Parallel::apply_matrix_vector_product<4, nq, true, true>(
                        quad_to_boundary, face_data, values + offset, 1, stride);
                    }
                }

              team_member.team_barrier();
              stride *= nq;
            }
        }
    }



    // Cells per batch, teams and threads per team of the batched launch,
    // as the hand-written kernels choose them: scratch_per_cell entries per
    // cell in shmemPerBlock bytes, half as many teams as batches,
    // threads_per_cell threads per cell; explicit values win.
    struct LaunchParameters
    {
      int cells_per_batch;
      int n_blocks;
      int threads_per_block;
    };

    template <typename Number>
    LaunchParameters
    launch_parameters(const int          n_cells,
                      const int          scratch_per_cell,
                      const int          threads_per_cell,
                      const unsigned int n_cells_per_batch,
                      const unsigned int n_blocks,
                      const unsigned int threads_per_block)
    {
      LaunchParameters result;

      result.cells_per_batch = (n_cells_per_batch == numbers::invalid_unsigned_int) ?
                                 (shmemPerBlock / (scratch_per_cell * sizeof(Number))) :
                                 n_cells_per_batch;
      if (result.cells_per_batch == 0)
        result.cells_per_batch = 1;
      else if (result.cells_per_batch > n_cells)
        result.cells_per_batch = n_cells;

      result.n_blocks =
        std::max(1,
                 (n_blocks == numbers::invalid_unsigned_int) ?
                   ((n_cells + result.cells_per_batch - 1) / result.cells_per_batch / 2) :
                   static_cast<int>(n_blocks));

      result.threads_per_block = std::max(1,
                                          (threads_per_block == numbers::invalid_unsigned_int) ?
                                            threads_per_cell * result.cells_per_batch :
                                            static_cast<int>(threads_per_block));

      return result;
    }



    // Kokkos::LaunchBounds of a batched launch with the default sizes of
    // launch_parameters(): the team size, and as many teams per SM as fit
    // with registers_per_thread each (sm_70 to sm_90: 4 sub-partitions of 16K
    // registers, each holding whole warps). Without bounds nvcc spends spare
    // registers on loads in flight, which costs occupancy with these small
    // teams. registers_per_thread = 0: no bounds.
    template <typename Number, int scratch_per_cell, int threads_per_cell, int registers_per_thread>
    struct BatchedLaunchBounds
    {
      static constexpr int cells_per_batch =
        std::max<int>(1, shmemPerBlock / (scratch_per_cell * sizeof(Number)));
      static constexpr int max_threads = threads_per_cell * cells_per_batch;
      static constexpr int min_teams =
        (registers_per_thread > 0) ?
          std::max(1, 4 * (16384 / (32 * registers_per_thread)) / ((max_threads + 31) / 32)) :
          0;

      using type = std::conditional_t<(registers_per_thread > 0),
                                      Kokkos::LaunchBounds<max_threads, min_teams>,
                                      Kokkos::LaunchBounds<>>;
    };



    // compute_cell() written with the sum-factorization primitives of
    // Custom::Parallel::EvaluatorTensorProduct.
    template <int dim, int nm, int nq, typename Number>
    void
    compute_cell_abstracted(
      const DeviceView<Number> shape_values,
      const DeviceView<Number> co_shape_gradients,
      const DeviceView<Number> geometric_transformation_cell,
      const DeviceView<Number> vector_in,
      DeviceView<Number>       vector_out,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                                                                   interpolate_quad_to_boundary,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads,
      const DoFIndicesView                                         dof_indices,
      const unsigned int                                           n_cells,
      const unsigned int n_cells_per_batch = numbers::invalid_unsigned_int,
      const unsigned int n_blocks          = numbers::invalid_unsigned_int,
      const unsigned int threads_per_block = numbers::invalid_unsigned_int)
    {
      static_assert(dim == 2 || dim == 3, "only dim = 2, 3");
      static_assert(nq >= nm, "scratch slots are sized for nq^dim");

      constexpr int nq_total         = Utilities::pow(nq, dim);
      constexpr int n_scratch_arrays = 1 + dim; // values and gradients in each direction

      const int nelmt = n_cells;

      const LaunchParameters launch        = launch_parameters<Number>(nelmt,
                                                                n_scratch_arrays * nq_total,
                                                                Utilities::pow(nq, dim - 1),
                                                                n_cells_per_batch,
                                                                n_blocks,
                                                                threads_per_block);
      const int              nelmtPerBatch = launch.cells_per_batch;

      const int ssize = nm * nq +                                    // shape values
                        nq * nq +                                    // co-shape gradients
                        4 * nq +                                     // interpolate quad to boundary
                        n_scratch_arrays * nelmtPerBatch * nq_total; // values, gradients

      const int shmem_size = ssize * sizeof(Number);

      // lowest spill-free register count, nvcc 13.0 sm_90, 3D, nm = nq <= 5;
      // no bounds elsewhere
      constexpr int registers = (dim == 3 && nm == nq && nq <= 5) ?
                                  (sizeof(Number) == 8 ? 32 + 8 * nq : (nq <= 4 ? 40 : 48)) :
                                  0;
      using Bounds            = BatchedLaunchBounds<Number,
                                         n_scratch_arrays * nq_total,
                                         Utilities::pow(nq, dim - 1),
                                         registers>;
      AssertThrow(registers == 0 || launch.threads_per_block <= Bounds::max_threads,
                  ExcMessage("team size above the launch bound"));

      using Policy      = Kokkos::TeamPolicy<typename Bounds::type>;
      using member_type = typename Policy::member_type;
      Policy policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "dg_compute_cell_abstracted", policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values       = scratch;
          Number *s_co_shape_gradients = s_shape_values + nm * nq;
          Number *s_quad_to_boundary   = s_co_shape_gradients + nq * nq;
          Number *s_values             = s_quad_to_boundary + 4 * nq;
          Number *s_gradients          = s_values + nelmtPerBatch * nq_total;

          const int slot = nelmtPerBatch * nq_total;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < nm * nq; tid += blockSize)
            s_shape_values[tid] = shape_values[tid];

          for (int tid = threadIdx; tid < nq * nq; tid += blockSize)
            s_co_shape_gradients[tid] = co_shape_gradients[tid];

          for (int tid = threadIdx; tid < nq; tid += blockSize)
            {
              s_quad_to_boundary[0 * nq + tid] = interpolate_quad_to_boundary(0, tid, 0);
              s_quad_to_boundary[1 * nq + tid] = interpolate_quad_to_boundary(0, tid, 1);
              s_quad_to_boundary[2 * nq + tid] = interpolate_quad_to_boundary(1, tid, 0);
              s_quad_to_boundary[3 * nq + tid] = interpolate_quad_to_boundary(1, tid, 1);
            }
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;
               eb += team_member.league_size())
            {
              const int first_cell = eb * nelmtPerBatch;
              const int c_nelmtPerBatch =
                (first_cell + nelmtPerBatch > nelmt) ? (nelmt - first_cell) : nelmtPerBatch;

              const Custom::Parallel::
                EvaluatorTensorProduct<Custom::Parallel::evaluate_general, dim, nm, nq, Number>
                  eval(team_member,
                       s_shape_values,
                       nullptr,
                       s_co_shape_gradients,
                       nullptr,
                       c_nelmtPerBatch,
                       threadIdx,
                       blockSize);

              Number *g0 = s_gradients;
              Number *g1 = s_gradients + slot;

              read_dof_values<dim, nm>(team_member,
                                       dof_indices,
                                       vector_in,
                                       s_values,
                                       first_cell,
                                       c_nelmtPerBatch,
                                       threadIdx,
                                       blockSize);

              // dofs -> quadrature points
              if constexpr (dim == 2)
                {
                  eval.template value<0, true, false>(s_values, g0);
                  eval.template value<1, true, false>(g0, s_values);
                }
              else
                {
                  eval.template value<0, true, false>(s_values, g0);
                  eval.template value<1, true, false>(g0, g1);
                  eval.template value<2, true, false>(g1, s_values);
                }

              interpolate_faces<dim, nq, false>(team_member,
                                                s_quad_to_boundary,
                                                s_values,
                                                face_values_at_quads,
                                                face_normal_derivatives_at_quads,
                                                first_cell,
                                                c_nelmtPerBatch,
                                                threadIdx,
                                                blockSize);

              // gradients times G, then divergence
              {
                constexpr int symmetric_tensor_dimension = (dim * (dim + 1)) / 2;
                eval.template co_gradient_and_multiply_tensor<true>(
                  s_values,
                  s_gradients,
                  slot,
                  geometric_transformation_cell.data() +
                    static_cast<std::size_t>(first_cell) * symmetric_tensor_dimension * nq_total);
              }

              eval.template co_gradient<true, false>(s_gradients, s_values, slot);

              // quadrature points -> dofs
              if constexpr (dim == 2)
                {
                  eval.template value<1, false, false>(s_values, g0);
                  eval.template value<0, false, false>(g0, s_values);
                }
              else
                {
                  eval.template value<2, false, false>(s_values, g0);
                  eval.template value<1, false, false>(g0, g1);
                  eval.template value<0, false, false>(g1, s_values);
                }

              write_dof_values<dim, nm, false>(team_member,
                                               dof_indices,
                                               s_values,
                                               vector_out,
                                               first_cell,
                                               c_nelmtPerBatch,
                                               threadIdx,
                                               blockSize);
            }
        });
      Kokkos::fence();
    }



  } // namespace DG
} // namespace BK3

DEAL_II_NAMESPACE_CLOSE

#endif
