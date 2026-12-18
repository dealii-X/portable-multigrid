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
    // points of all 2*dim faces, values:
    //   transpose = false: cell values -> face values
    //   transpose = true:  face values and normal derivatives -> cell values,
    //                      summed over the directions (the adjoint)
    // quad_to_boundary: 4 x nq, rows value at x=0, value at x=1, derivative at
    // x=0, derivative at x=1. Face point m enumerates the tangential
    // directions lexicographically. A thread per face point and the line of
    // cell points through it along the direction. size_t cell: Kokkos
    // computes the LayoutLeft offset in the type of the indices.
    template <int dim, int nq, bool transpose, typename Number>
    DEAL_II_HOST_DEVICE inline void
    interpolate_values_to_faces(
      const Custom::Parallel::TeamHandle                                 &team_member,
      const Number                                                       *quad_to_boundary,
      Number                                                             *values,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> &face_values,
      const std::size_t                                                   first_cell,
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
              const std::size_t cell = first_cell + e;

              int stride = 1;
              for (int d = 0; d < dim; ++d)
                {
                  const int offset = e * nq_total + (m / stride) * stride * nq + m % stride;

                  Number face_data[2];
                  Custom::Parallel::apply_matrix_vector_product<2, nq, false, false>(
                    quad_to_boundary, values + offset, face_data, stride, 1);

                  face_values(m, 2 * d, cell)                 = face_data[0];
                  face_values(m, 2 * d + 1, cell)             = face_data[1];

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
                  const std::size_t cell = first_cell + e;

                  const int offset = e * nq_total + (m / stride) * stride * nq + m % stride;

                  const Number face_data[2] = {face_values(m, 2 * d, cell),
                                               face_values(m, 2 * d + 1, cell)};

                  if (d == 0)
                    {
                      Custom::Parallel::apply_matrix_vector_product<2, nq, true, false>(
                        quad_to_boundary, face_data, values + offset, 1, stride);
                    }
                  else
                    {
                      Custom::Parallel::apply_matrix_vector_product<2, nq, true, true>(
                        quad_to_boundary, face_data, values + offset, 1, stride);
                    }
                }

              team_member.team_barrier();
              stride *= nq;
            }
        }
    }


    // Interpolation between the cell quadrature points and the quadrature
    // points of all 2*dim faces, values and reference normal derivatives:
    //   transpose = false: cell values -> face values and normal derivatives
    //   transpose = true:  face values and normal derivatives -> cell values,
    //                      summed over the directions (the adjoint)
    // quad_to_boundary: 4 x nq, rows value at x=0, value at x=1, derivative at
    // x=0, derivative at x=1. Face point m enumerates the tangential
    // directions lexicographically. A thread per face point and the line of
    // cell points through it along the direction. size_t cell: Kokkos
    // computes the LayoutLeft offset in the type of the indices.
    template <int dim, int nq, bool transpose, typename Number>
    DEAL_II_HOST_DEVICE inline void
    interpolate_faces(
      const Custom::Parallel::TeamHandle                                 &team_member,
      const Number                                                       *quad_to_boundary,
      Number                                                             *values,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> &face_values,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> &face_normal_derivatives,
      const std::size_t                                                   first_cell,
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
              const std::size_t cell = first_cell + e;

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
                  const std::size_t cell = first_cell + e;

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
    // teams. Capped at the teams the shared memory of an SM holds (1 KB for
    // the fixed arrays, Kokkos' 8 (team size + 2) bytes), else Kokkos finds
    // no valid team size. registers_per_thread = 0: no bounds.
    template <typename Number, int scratch_per_cell, int threads_per_cell, int registers_per_thread>
    struct BatchedLaunchBounds
    {
#if defined(KOKKOS_ARCH_AMPERE80)
      static constexpr int shared_memory_per_sm = 167936;
#elif defined(KOKKOS_ARCH_HOPPER90)
      static constexpr int shared_memory_per_sm = 233472;
#else
      static constexpr int shared_memory_per_sm = 98304;
#endif
      static constexpr int cells_per_batch =
        std::max<int>(1, shmemPerBlock / (scratch_per_cell * sizeof(Number)));
      static constexpr int max_threads = threads_per_cell * cells_per_batch;
      static constexpr int shared_memory_per_team =
        cells_per_batch * scratch_per_cell * sizeof(Number) + 1024 + 8 * (max_threads + 2);
      static constexpr int min_teams =
        (registers_per_thread > 0) ?
          std::max(1,
                   std::min(4 * (16384 / (32 * registers_per_thread)) / ((max_threads + 31) / 32),
                            shared_memory_per_sm / shared_memory_per_team)) :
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

      // lowest spill-free register count, nvcc 13.0 sm_90 and sm_80, 3D,
      // nm = nq <= 5; no bounds elsewhere
#ifdef KOKKOS_ARCH_AMPERE80
      constexpr int registers_double_nq4 = 72;
#else
      constexpr int registers_double_nq4 = 64;
#endif
      constexpr int registers = (dim == 3 && nm == nq && nq <= 5) ?
                                  (sizeof(Number) == 8 ?
                                     (nq == 4 ? registers_double_nq4 : 32 + 8 * nq) :
                                     (nq <= 4 ? 40 : 48)) :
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



    // Geometry entry i on side `side` of a face: inner faces store both
    // sides (View *[2]), boundary faces one. size_t: Kokkos computes the
    // LayoutLeft offset i + extent(0) * side in the type of the indices.
    template <typename Number>
    DEAL_II_HOST_DEVICE inline Number
    side_entry(const Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> &view,
               const std::size_t                                                    i,
               const int                                                            side)
    {
      return view(i, side);
    }

    template <typename Number>
    DEAL_II_HOST_DEVICE inline Number
    side_entry(const Kokkos::View<Number *, MemorySpace::Default::kokkos_space> &view,
               const std::size_t                                                 i,
               const int)
    {
      return view(i);
    }



    // compute_inner_faces() (n_sides = 2) and compute_boundary_faces()
    // (n_sides = 1) written with the sum-factorization primitives of
    // Custom::Parallel::EvaluatorTensorProduct in dim - 1 dimensions. The sides
    // of the batch are consecutive elements of the face evaluator, so one
    // co_gradient() serves both. Reads the cell-side values and reference
    // normal derivatives at the face points, overwrites them with the SIPG
    // test contributions.
    template <int dim, int nm, int nq, typename Number, int n_sides, typename GeometryView>
    void
    compute_faces_abstracted(
      const char                                                      *label,
      const DeviceView<Number>                                         co_shape_gradients,
      const GeometryView                                               jacobians_times_normal,
      const GeometryView                                               jxw_values,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space> penalty_parameters,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>     face_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads,
      const Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space> face_info,
      const unsigned int                                                        n_faces,
      const unsigned int                                                        n_faces_per_batch,
      const unsigned int                                                        n_blocks,
      const unsigned int                                                        threads_per_block)
    {
      static_assert(dim == 2 || dim == 3, "only dim = 2, 3");
      static_assert(n_sides == 1 || n_sides == 2, "inner (2) or boundary (1) faces");

      constexpr int nq_total_face = Utilities::pow(nq, dim - 1);
      // per side: values and the dim - 1 tangential derivatives
      constexpr int n_scratch_arrays = n_sides * dim;

      const int nelmt = n_faces;

      const LaunchParameters launch        = launch_parameters<Number>(nelmt,
                                                                n_scratch_arrays * nq_total_face,
                                                                Utilities::pow(nq, dim - 2),
                                                                n_faces_per_batch,
                                                                n_blocks,
                                                                threads_per_block);
      const int              nelmtPerBatch = launch.cells_per_batch;

      const int ssize = nq * nq +                                         // co-shape gradients
                        n_scratch_arrays * nelmtPerBatch * nq_total_face; // values, derivatives

      const int shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        label, policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_co_shape_gradients = scratch;
          Number *s_values             = s_co_shape_gradients + nq * nq;
          Number *s_tangential         = s_values + n_sides * nelmtPerBatch * nq_total_face;

          const int component_stride = n_sides * nelmtPerBatch * nq_total_face;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < nq * nq; tid += blockSize)
            s_co_shape_gradients[tid] = co_shape_gradients[tid];
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;
               eb += team_member.league_size())
            {
              const int first_face = eb * nelmtPerBatch;
              const int c_nelmtPerBatch =
                (first_face + nelmtPerBatch > nelmt) ? (nelmt - first_face) : nelmtPerBatch;

              // side s of face e is element s * c_nelmtPerBatch + e
              const int side_stride = c_nelmtPerBatch * nq_total_face;

              const Custom::Parallel::
                EvaluatorTensorProduct<Custom::Parallel::evaluate_general, dim - 1, nq, nq, Number>
                  eval(team_member,
                       nullptr,
                       nullptr,
                       s_co_shape_gradients,
                       nullptr,
                       n_sides * c_nelmtPerBatch,
                       threadIdx,
                       blockSize);

              // values on the sides
              for (int tid = threadIdx; tid < c_nelmtPerBatch * nq_total_face; tid += blockSize)
                {
                  const int f = first_face + tid / nq_total_face;
                  const int m = tid % nq_total_face;

                  for (int s = 0; s < n_sides; ++s)
                    s_values[s * side_stride + tid] =
                      face_values_at_quads(m, face_info(f, 2 + s), face_info(f, s));
                }
              team_member.team_barrier();

              // tangential derivatives
              eval.template co_gradient<false, false>(s_values, s_tangential, component_stride);

              // normal derivatives, SIPG flux, test contributions
              for (int tid = threadIdx; tid < c_nelmtPerBatch * nq_total_face; tid += blockSize)
                {
                  const int f = first_face + tid / nq_total_face;
                  const int m = tid % nq_total_face;

                  const int normal_direction = face_info(f, 2) / 2;

                  Number u[n_sides], normal_derivative[n_sides], jac_per_n[n_sides][dim],
                    jxw[n_sides];

                  for (int s = 0; s < n_sides; ++s)
                    {
                      jxw[s] = side_entry(jxw_values, f * nq_total_face + m, s);
                      for (int d = 0; d < dim; ++d)
                        jac_per_n[s][d] =
                          side_entry(jacobians_times_normal,
                                     f * dim * nq_total_face + d * nq_total_face + m,
                                     s);

                      u[s] = s_values[s * side_stride + tid];

                      // tangential direction t of the face is reference
                      // direction t + (t >= normal_direction)
                      Number tangential =
                        s_tangential[s * side_stride + tid] * jac_per_n[s][normal_direction == 0];
                      for (int t = 1; t < dim - 1; ++t)
                        tangential += s_tangential[t * component_stride + s * side_stride + tid] *
                                      jac_per_n[s][t + (t >= normal_direction)];

                      normal_derivative[s] =
                        face_normal_derivatives_at_quads(m, face_info(f, 2 + s), face_info(f, s)) *
                        jac_per_n[s][normal_direction];
                      normal_derivative[s] += tangential;
                    }

                  Number solution_jump, average_normal_derivative;
                  if constexpr (n_sides == 2)
                    {
                      solution_jump = u[0] - u[1];
                      average_normal_derivative =
                        0.5 * (normal_derivative[0] + normal_derivative[1]);
                    }
                  else
                    {
                      // homogeneous Dirichlet (boundary id 0) or Neumann
                      const bool   dirichlet = face_info(f, 3) == 0;
                      const Number u_outer   = dirichlet ? -u[0] : u[0];
                      const Number normal_derivative_outer =
                        dirichlet ? normal_derivative[0] : -normal_derivative[0];

                      solution_jump = u[0] - u_outer;
                      average_normal_derivative =
                        0.5 * (normal_derivative[0] + normal_derivative_outer);
                    }

                  const Number sigma       = penalty_parameters(f);
                  const Number value_test  = solution_jump * sigma - average_normal_derivative;
                  const Number normal_test = -0.5 * solution_jump;

                  for (int s = 0; s < n_sides; ++s)
                    {
                      s_values[s * side_stride + tid] = (s == 0 ? 1 : -1) * value_test * jxw[s];

                      s_tangential[s * side_stride + tid] =
                        normal_test * jac_per_n[s][normal_direction == 0] * jxw[s];
                      for (int t = 1; t < dim - 1; ++t)
                        s_tangential[t * component_stride + s * side_stride + tid] =
                          normal_test * jac_per_n[s][t + (t >= normal_direction)] * jxw[s];

                      face_normal_derivatives_at_quads(m, face_info(f, 2 + s), face_info(f, s)) =
                        normal_test * jac_per_n[s][normal_direction] * jxw[s];
                    }
                }
              team_member.team_barrier();

              // values += transposed tangential derivatives
              eval.template co_gradient<true, true>(s_tangential, s_values, component_stride);

              for (int tid = threadIdx; tid < c_nelmtPerBatch * nq_total_face; tid += blockSize)
                {
                  const int f = first_face + tid / nq_total_face;
                  const int m = tid % nq_total_face;

                  for (int s = 0; s < n_sides; ++s)
                    face_values_at_quads(m, face_info(f, 2 + s), face_info(f, s)) =
                      s_values[s * side_stride + tid];
                }
              team_member.team_barrier();
            }
        });
    }



    template <int dim, int nm, int nq, typename Number>
    void
    compute_inner_faces_abstracted(
      const DeviceView<Number>                                            co_shape_gradients,
      const Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jacobians_times_normal,
      const Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jxw_values,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    penalty_parameters,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>        face_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads,
      const Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space> face_info,
      const unsigned int                                                        n_faces,
      const unsigned int n_faces_per_batch = numbers::invalid_unsigned_int,
      const unsigned int n_blocks          = numbers::invalid_unsigned_int,
      const unsigned int threads_per_block = numbers::invalid_unsigned_int)
    {
      compute_faces_abstracted<dim, nm, nq, Number, 2>("dg_compute_inner_faces_abstracted",
                                                       co_shape_gradients,
                                                       jacobians_times_normal,
                                                       jxw_values,
                                                       penalty_parameters,
                                                       face_values_at_quads,
                                                       face_normal_derivatives_at_quads,
                                                       face_info,
                                                       n_faces,
                                                       n_faces_per_batch,
                                                       n_blocks,
                                                       threads_per_block);
    }



    template <int dim, int nm, int nq, typename Number>
    void
    compute_boundary_faces_abstracted(
      const DeviceView<Number>                                         co_shape_gradients,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space> jacobians_times_normal,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space> jxw_values,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space> penalty_parameters,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>     face_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads,
      const Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space> face_info,
      const unsigned int                                                        n_faces,
      const unsigned int n_faces_per_batch = numbers::invalid_unsigned_int,
      const unsigned int n_blocks          = numbers::invalid_unsigned_int,
      const unsigned int threads_per_block = numbers::invalid_unsigned_int)
    {
      compute_faces_abstracted<dim, nm, nq, Number, 1>("dg_compute_boundary_faces_abstracted",
                                                       co_shape_gradients,
                                                       jacobians_times_normal,
                                                       jxw_values,
                                                       penalty_parameters,
                                                       face_values_at_quads,
                                                       face_normal_derivatives_at_quads,
                                                       face_info,
                                                       n_faces,
                                                       n_faces_per_batch,
                                                       n_blocks,
                                                       threads_per_block);
    }



    // distribute_face_to_global() written with interpolate_faces<transpose> and the
    // sum-factorization primitives of Custom::Parallel::EvaluatorTensorProduct:
    // the face contributions at the face quadrature points go to the cell
    // quadrature points, then to the dofs, and are added to vector_out.
    template <int dim, int nm, int nq, typename Number>
    void
    distribute_face_to_global_abstracted(
      const DeviceView<Number> shape_values,
      DeviceView<Number>       vector_out,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
        interpolate_quad_to_boundary,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_values_at_quads,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                           face_normal_derivatives_at_quads,
      const DoFIndicesView dof_indices,
      const unsigned int   n_cells,
      const unsigned int   n_cells_per_batch = numbers::invalid_unsigned_int,
      const unsigned int   n_blocks          = numbers::invalid_unsigned_int,
      const unsigned int   threads_per_block = numbers::invalid_unsigned_int)
    {
      static_assert(dim == 2 || dim == 3, "only dim = 2, 3");
      static_assert(nq >= nm, "scratch slots are sized for nq^dim");

      constexpr int nq_total         = Utilities::pow(nq, dim);
      constexpr int n_scratch_arrays = dim; // values and dim - 1 temporaries

      const int nelmt = n_cells;

      const LaunchParameters launch        = launch_parameters<Number>(nelmt,
                                                                n_scratch_arrays * nq_total,
                                                                Utilities::pow(nq, dim - 1),
                                                                n_cells_per_batch,
                                                                n_blocks,
                                                                threads_per_block);
      const int              nelmtPerBatch = launch.cells_per_batch;

      const int ssize = nm * nq +                                    // shape values
                        4 * nq +                                     // interpolate quad to boundary
                        n_scratch_arrays * nelmtPerBatch * nq_total; // values, temporaries

      const int shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "dg_distribute_face_to_global_abstracted", policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values     = scratch;
          Number *s_quad_to_boundary = s_shape_values + nm * nq;
          Number *s_values           = s_quad_to_boundary + 4 * nq;

          const int slot = nelmtPerBatch * nq_total;
          Number   *t0   = s_values + slot;
          Number   *t1   = s_values + 2 * slot;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < nm * nq; tid += blockSize)
            s_shape_values[tid] = shape_values[tid];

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
                       nullptr,
                       nullptr,
                       c_nelmtPerBatch,
                       threadIdx,
                       blockSize);

              interpolate_faces<dim, nq, true>(team_member,
                                               s_quad_to_boundary,
                                               s_values,
                                               face_values_at_quads,
                                               face_normal_derivatives_at_quads,
                                               first_cell,
                                               c_nelmtPerBatch,
                                               threadIdx,
                                               blockSize);

              // quadrature points -> dofs
              if constexpr (dim == 2)
                {
                  eval.template value<1, false, false>(s_values, t0);
                  eval.template value<0, false, false>(t0, s_values);
                }
              else
                {
                  eval.template value<2, false, false>(s_values, t0);
                  eval.template value<1, false, false>(t0, t1);
                  eval.template value<0, false, false>(t1, s_values);
                }

              write_dof_values<dim, nm, true>(team_member,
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
