#ifndef bk3_kokkos_kernels_h
#define bk3_kokkos_kernels_h

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include <vector>

#include "matrix_free/portable_evaluation_kernels.h"

DEAL_II_NAMESPACE_OPEN

namespace BK3
{
  namespace Parallel
  {

    template <typename Number>
    using DeviceView = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>;

    using DoFIndicesView = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>;

    using CellRangeIdView = Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>;

    using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;

    namespace internal
    {
      // Number of compute units the backend can run teams on concurrently:
      // streaming multiprocessors on CUDA/HIP, hardware threads elsewhere.
      inline int
      n_compute_units(const ExecutionSpace &exec)
      {
#if defined(KOKKOS_ENABLE_CUDA)
        if constexpr (std::is_same_v<ExecutionSpace, Kokkos::Cuda>)
          return exec.cuda_device_prop().multiProcessorCount;
#endif
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>)
          return exec.hip_device_prop().multiProcessorCount;
#endif
        return std::max(1, exec.concurrency());
      }

      // Largest batch size whose per-team scratch fits the backend's limit.
      // shmem_bytes(n) must be monotone in n.
      template <typename ShmemBytes>
      int
      clamp_batch_to_scratch(int nelmtPerBatch, const ShmemBytes &shmem_bytes)
      {
        const std::size_t scratch_max = Kokkos::TeamPolicy<ExecutionSpace>::scratch_size_max(0);
        while (nelmtPerBatch > 1 && shmem_bytes(nelmtPerBatch) > scratch_max)
          --nelmtPerBatch;
        return nelmtPerBatch;
      }

      // Team policy for a batch kernel: the requested team size clamped to
      // what the backend allows for this functor and scratch size; one team
      // per batch while that is at most two teams per compute unit, half as
      // many beyond, unless a league size was requested explicitly.
      template <typename Functor>
      Kokkos::TeamPolicy<ExecutionSpace>
      make_team_policy(const ExecutionSpace &exec,
                       const Functor        &functor,
                       const int             n_batches,
                       const unsigned int    requested_blocks,
                       const int             requested_team_size,
                       const std::size_t     shmem_bytes)
      {
        Kokkos::TeamPolicy<ExecutionSpace> probe(exec, 1, Kokkos::AUTO);
        probe.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));
        const int team_size_max = probe.team_size_max(functor, Kokkos::ParallelForTag());
        const int team_size     = std::max(1, std::min(requested_team_size, team_size_max));

        int n_blocks;
        if (requested_blocks != numbers::invalid_unsigned_int)
          n_blocks = std::max(1, static_cast<int>(requested_blocks));
        else if (n_batches <= 2 * n_compute_units(exec))
          n_blocks = std::max(1, n_batches);
        else
          n_blocks = std::max(1, n_batches / 2);

        Kokkos::TeamPolicy<ExecutionSpace> policy(exec, n_blocks, team_size);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));
        return policy;
      }
    } // namespace internal


    // Launches on `exec` and returns without fencing; the caller fences
    // before any host or MPI access to d_out.
    // The default last step of KokkosKernelAbstracted(): distribute the cell
    // results to the destination vector
    struct NoEpilogue
    {
      static constexpr bool active = false;
    };

    // Residual and polynomial restriction fused into KokkosKernelAbstracted()
    // instead of the distribution of A_K x_K (as ExaDG's restrict_residual()):
    // with R = P^T and the cell prolongation P_K = P_1d x P_1d x P_1d,
    //   coarse += R (rhs - A x) = sum_K S_c^T P_K^T (m_K o rhs_K - A_K x_K),
    // where A_K x_K is the unassembled cell result on the unconstrained rows
    // (all rows of the cell, ghost rows included), and the mask m_K is 1 for
    // the one cell that reads a locally owned unconstrained DoF of rhs, 0
    // otherwise. prolongation(i * nf + j): fine node j of coarse function i
    // in 1D; coarse_dofs(i, cell): coarse DoF of lexicographic index i,
    // invalid for constrained ones. dim == 3.
    template <int nf, int nc, typename Number>
    struct PRestrictionEpilogue
    {
      static constexpr bool active = true;

      const Number                                                     *rhs    = nullptr;
      Number                                                           *coarse = nullptr;
      Kokkos::View<Number **, MemorySpace::Default::kokkos_space>       mask;
      Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> coarse_dofs;
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space>        prolongation;

      // values: the cell results, cell e at values + e * nf^3; scratch: two
      // regions of n_per_batch * scratch_stride entries
      template <typename Member>
      KOKKOS_INLINE_FUNCTION void
      operator()(const Member          &team_member,
                 Number                *values,
                 Number                *scratch,
                 const DoFIndicesView  &dof_indices,
                 const CellRangeIdView &cell_range_ids,
                 const int              batch_index,
                 const int              n_per_batch,
                 const int              c_n,
                 const int              thread_id,
                 const int              block_size,
                 const int              scratch_stride) const
      {
        constexpr int nf2 = nf * nf, nf3 = nf2 * nf, nc2 = nc * nc, nc3 = nc2 * nc;
        static_assert(nf2 * nc <= nf3 && nf * nc2 <= nf3, "Scratch size");

        const auto cell_of = [&](const int e)
        {
          unsigned int cell = batch_index * n_per_batch + e;
          if (cell_range_ids.size() > 0)
            cell = cell_range_ids(cell);
          return cell;
        };
        const Number *P = prolongation.data();

        // v = m o rhs - A_K x_K on the unconstrained rows
        for (int tid = thread_id; tid < c_n * nf3; tid += block_size)
          {
            const int          e    = tid / nf3;
            const int          l    = tid % nf3;
            const unsigned int cell = cell_of(e);
            const unsigned int dof  = dof_indices(l, cell);
            Number             v    = 0;
            if (dof != numbers::invalid_unsigned_int)
              {
                const Number m = mask(l, cell);
                v              = (m != Number(0) ? m * rhs[dof] : Number(0)) - values[tid];
              }
            values[tid] = v;
          }
        team_member.team_barrier();

        // x: t1[(k nf + j) nc + a] = sum_i P[a nf + i] v[(k nf + j) nf + i]
        for (int tid = thread_id; tid < c_n * nf2 * nc; tid += block_size)
          {
            const int     e  = tid / (nf2 * nc);
            const int     r  = tid % (nf2 * nc);
            const int     a  = r % nc;
            const int     kj = r / nc;
            const Number *v  = values + e * nf3 + kj * nf;
            Number        sum = 0;
            for (int i = 0; i < nf; ++i)
              sum += P[a * nf + i] * v[i];
            scratch[e * scratch_stride + r] = sum;
          }
        team_member.team_barrier();

        // y: t2[(k nc + b) nc + a] = sum_j P[b nf + j] t1[(k nf + j) nc + a]
        for (int tid = thread_id; tid < c_n * nf * nc2; tid += block_size)
          {
            const int     e   = tid / (nf * nc2);
            const int     r   = tid % (nf * nc2);
            const int     a   = r % nc;
            const int     b   = (r / nc) % nc;
            const int     k   = r / nc2;
            const Number *t1  = scratch + e * scratch_stride + k * nf * nc + a;
            Number        sum = 0;
            for (int j = 0; j < nf; ++j)
              sum += P[b * nf + j] * t1[j * nc];
            scratch[(n_per_batch + e) * scratch_stride + r] = sum;
          }
        team_member.team_barrier();

        // z and the sum into the coarse vector
        for (int tid = thread_id; tid < c_n * nc3; tid += block_size)
          {
            const int     e   = tid / nc3;
            const int     r   = tid % nc3;
            const int     ab  = r % nc2;
            const int     c   = r / nc2;
            const Number *t2  = scratch + (n_per_batch + e) * scratch_stride + ab;
            Number        sum = 0;
            for (int k = 0; k < nf; ++k)
              sum += P[c * nf + k] * t2[k * nc2];
            const unsigned int coarse_dof = coarse_dofs(r, cell_of(e));
            if (coarse_dof != numbers::invalid_unsigned_int)
              Kokkos::atomic_add(&coarse[coarse_dof], sum);
          }
        team_member.team_barrier();
      }
    };

    template <int dim,
              int fe_degree,
              int n_q_points_1d,
              typename Number,
              typename Epilogue = NoEpilogue>
    void
    KokkosKernelAbstracted(const ExecutionSpace    &exec,
                           const DeviceView<Number> d_shape_values,
                           const DeviceView<Number> d_co_shape_gradients,
                           const DeviceView<Number> d_G,
                           const DeviceView<Number> d_in,
                           DeviceView<Number>       d_out,
                           const DoFIndicesView     dof_indices,
                           const unsigned int       n_cells,
                           const unsigned int       n_blocks       = numbers::invalid_unsigned_int,
                           const unsigned int    threads_per_block = numbers::invalid_unsigned_int,
                           const unsigned int    n_cells_per_batch = numbers::invalid_unsigned_int,
                           const CellRangeIdView cell_range_ids    = CellRangeIdView(),
                           const Epilogue        epilogue          = Epilogue())
    {
      if (n_cells == 0)
        return;

      constexpr int n_quad_points_total = Utilities::pow(n_q_points_1d, dim);
      constexpr int n_local_dofs_1d     = fe_degree + 1;

      // finding the batch size
      constexpr int shmemPerBlock = 10800; // total shared memory used per block (KB)

      constexpr int n_scratch_arrays = 1 + dim;

      if (cell_range_ids.size() > 0)
        AssertDimension(cell_range_ids.size(), n_cells);

      const int nelmt = n_cells;

      // shape values + co-shape gradients + values slot + dim gradients-pool slots
      const auto shmem_bytes = [](const int n_cells_in_batch) {
        return static_cast<std::size_t>(n_local_dofs_1d * n_q_points_1d +
                                        n_q_points_1d * n_q_points_1d +
                                        n_scratch_arrays * n_cells_in_batch *
                                          n_quad_points_total) *
               sizeof(Number);
      };

      const int nelmtPerBatch = internal::clamp_batch_to_scratch(
        std::max(1,
                 ((n_cells_per_batch == numbers::invalid_unsigned_int) ?
                    static_cast<int>(shmemPerBlock / (n_scratch_arrays * n_quad_points_total) /
                                     sizeof(Number)) :
                    static_cast<int>(n_cells_per_batch))),
        shmem_bytes);

      const int n_batches = (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;

      const int threadsPerBlock =
        std::max(1,
                 ((threads_per_block == numbers::invalid_unsigned_int) ?
                    (Utilities::pow(n_q_points_1d, dim - 1) * nelmtPerBatch) :
                    static_cast<int>(threads_per_block)));

      {
        const unsigned int shmem_size = shmem_bytes(nelmtPerBatch);

        using member_type = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

        auto functor = KOKKOS_LAMBDA(member_type team_member) {
            Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

            Number *s_shape_values       = scratch;
            Number *s_co_shape_gradients = s_shape_values + n_q_points_1d * n_local_dofs_1d;

            Number *s_values    = s_co_shape_gradients + n_q_points_1d * n_q_points_1d;
            Number *s_gradients = s_values + nelmtPerBatch * n_quad_points_total;

            const int threadIdx = team_member.team_rank();
            const int blockSize = team_member.team_size();

            // copy to shared memory
            for (int tid = threadIdx; tid < n_local_dofs_1d * n_q_points_1d; tid += blockSize)
              {
                s_shape_values[tid] = d_shape_values[tid];
              }

            for (int tid = threadIdx; tid < n_q_points_1d * n_q_points_1d; tid += blockSize)
              {
                s_co_shape_gradients[tid] = d_co_shape_gradients[tid];
              }
            team_member.team_barrier();

            // element batch iteration
            int batchIdx = team_member.league_rank();

            while (batchIdx < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
              {
                // current nelmtPerBatch (edge case, last batch size can be
                // less)
                const int c_nelmtPerBatch = (batchIdx * nelmtPerBatch + nelmtPerBatch > nelmt) ?
                                              (nelmt - batchIdx * nelmtPerBatch) :
                                              nelmtPerBatch;

                // 1. read dof values from global memory to shared memory
                {
                  Custom::Parallel::read_dof_values<dim, n_local_dofs_1d>(team_member,
                                                                          dof_indices,
                                                                          cell_range_ids,
                                                                          d_in,
                                                                          s_values,
                                                                          batchIdx,
                                                                          nelmtPerBatch,
                                                                          c_nelmtPerBatch,
                                                                          threadIdx,
                                                                          blockSize);
                }


                const Custom::Parallel::
                  FEEvaluationImplTransformToCollocation<dim, fe_degree, n_q_points_1d, Number>
                    fe_eval(team_member,
                            s_shape_values,
                            s_co_shape_gradients,
                            nelmtPerBatch,
                            c_nelmtPerBatch,
                            batchIdx,
                            threadIdx,
                            blockSize);

                // 2. interpolate from dof values to quadrature points
                {
                  fe_eval.evaluate_values(s_values, s_values, s_gradients);
                }

                // 3. Evaluate Laplacian operator at quadrature points
                {
                  fe_eval.evaluate_gradients_and_multiply_symmetric_tensor(d_G,
                                                                           cell_range_ids,
                                                                           s_values,
                                                                           s_gradients);
                }

                // 4. integrate gradients to dof values
                {
                  fe_eval.integrate_gradients(s_gradients, s_values);
                }

                // 5. integrate values to dof values
                {
                  fe_eval.integrate_values(s_values, s_values, s_gradients);
                }

                // 6. distribute dof values from shared memory to global memory,
                // or the fused last step (s_gradients is free here)
                if constexpr (Epilogue::active)
                  {
                    static_assert(dim == 3, "Epilogues need dim == 3");
                    epilogue(team_member,
                             s_values,
                             s_gradients,
                             dof_indices,
                             cell_range_ids,
                             batchIdx,
                             nelmtPerBatch,
                             c_nelmtPerBatch,
                             threadIdx,
                             blockSize,
                             n_quad_points_total);
                  }
                else
                {
                  Custom::Parallel::distribute_local_to_global<dim, n_local_dofs_1d>(
                    team_member,
                    dof_indices,
                    cell_range_ids,
                    s_values,
                    d_out,
                    batchIdx,
                    nelmtPerBatch,
                    c_nelmtPerBatch,
                    threadIdx,
                    blockSize);
                }

                batchIdx += team_member.league_size();
              }
          };

        Kokkos::parallel_for(
          "vmult_bk3",
          internal::make_team_policy(
            exec, functor, n_batches, n_blocks, threadsPerBlock, shmem_size),
          functor);
      }
    }


    // Default execution-space instance, fenced before returning.
    template <int dim, int fe_degree, int n_q_points_1d, typename Number>
    void
    KokkosKernelAbstracted(const DeviceView<Number> d_shape_values,
                           const DeviceView<Number> d_co_shape_gradients,
                           const DeviceView<Number> d_G,
                           const DeviceView<Number> d_in,
                           DeviceView<Number>       d_out,
                           const DoFIndicesView     dof_indices,
                           const unsigned int       n_cells,
                           const unsigned int       n_blocks       = numbers::invalid_unsigned_int,
                           const unsigned int    threads_per_block = numbers::invalid_unsigned_int,
                           const unsigned int    n_cells_per_batch = numbers::invalid_unsigned_int,
                           const CellRangeIdView cell_range_ids    = CellRangeIdView())
    {
      KokkosKernelAbstracted<dim, fe_degree, n_q_points_1d, Number>(ExecutionSpace(),
                                                                    d_shape_values,
                                                                    d_co_shape_gradients,
                                                                    d_G,
                                                                    d_in,
                                                                    d_out,
                                                                    dof_indices,
                                                                    n_cells,
                                                                    n_blocks,
                                                                    threads_per_block,
                                                                    n_cells_per_batch,
                                                                    cell_range_ids);
      Kokkos::fence();
    }



    namespace internal
    {
      // JxW as Portable::MatrixFree stores it: a (q, cell) view per color.
      template <typename Number>
      struct JxWPerQuadAndCell
      {
        Kokkos::View<Number **, MemorySpace::Default::kokkos_space> view;

        KOKKOS_INLINE_FUNCTION Number
        operator()(const int q, const unsigned int cell) const
        {
          return view(q, cell);
        }
      };

      // JxW stored flat per cell: [cell * n_q_points + q].
      template <typename Number>
      struct JxWPerCell
      {
        DeviceView<Number> view;
        int                n_q_points;

        KOKKOS_INLINE_FUNCTION Number
        operator()(const int q, const unsigned int cell) const
        {
          return view[static_cast<std::size_t>(cell) * n_q_points + q];
        }
      };

      // Constant-unit-load RHS: seeds the quadrature-point buffer with JxW,
      // integrates values, scatters. Launched on `exec`, no fence.
      template <int dim, int fe_degree, int n_q_points_1d, typename Number, typename JxWAccessor>
      void
      KokkosRHSAbstractedImpl(const ExecutionSpace    &exec,
                              const DeviceView<Number> d_shape_values,
                              const JxWAccessor        jxw,
                              DeviceView<Number>       d_out,
                              const DoFIndicesView     dof_indices,
                              const unsigned int       n_cells,
                              const unsigned int       n_blocks,
                              const unsigned int       threads_per_block,
                              const unsigned int       n_cells_per_batch,
                              const CellRangeIdView    cell_range_ids)
      {
        if (n_cells == 0)
          return;

        constexpr int n_quad_points_total = Utilities::pow(n_q_points_1d, dim);
        constexpr int n_local_dofs_1d     = fe_degree + 1;

        constexpr int shmemPerBlock = 10800; // total shared memory used per block (KB)

        // 1 values slot + integrate_values() scratch: dim - 1 slots, 1 in 1D
        constexpr int n_scratch_arrays = 1 + std::max(dim - 1, 1);

        if (cell_range_ids.size() > 0)
          AssertDimension(cell_range_ids.size(), n_cells);

        const int nelmt = n_cells;

        // shape values + values slot + scratch slot(s)
        const auto shmem_bytes = [](const int n_cells_in_batch) {
          return static_cast<std::size_t>(n_local_dofs_1d * n_q_points_1d +
                                          n_scratch_arrays * n_cells_in_batch *
                                            n_quad_points_total) *
                 sizeof(Number);
        };

        const int nelmtPerBatch = internal::clamp_batch_to_scratch(
          std::max(1,
                   ((n_cells_per_batch == numbers::invalid_unsigned_int) ?
                      static_cast<int>(shmemPerBlock / (n_scratch_arrays * n_quad_points_total) /
                                       sizeof(Number)) :
                      static_cast<int>(n_cells_per_batch))),
          shmem_bytes);

        const int n_batches = (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;

        const int threadsPerBlock =
          std::max(1,
                   ((threads_per_block == numbers::invalid_unsigned_int) ?
                      (Utilities::pow(n_q_points_1d, dim - 1) * nelmtPerBatch) :
                      static_cast<int>(threads_per_block)));

        {
          const unsigned int shmem_size = shmem_bytes(nelmtPerBatch);

          using member_type = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

          auto functor = KOKKOS_LAMBDA(member_type team_member) {
              Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

              Number *s_shape_values = scratch;
              Number *s_values       = s_shape_values + n_q_points_1d * n_local_dofs_1d;
              Number *s_scratch      = s_values + nelmtPerBatch * n_quad_points_total;

              const int threadIdx = team_member.team_rank();
              const int blockSize = team_member.team_size();

              // copy to shared memory
              for (int tid = threadIdx; tid < n_local_dofs_1d * n_q_points_1d; tid += blockSize)
                {
                  s_shape_values[tid] = d_shape_values[tid];
                }
              team_member.team_barrier();

              // element batch iteration
              int batchIdx = team_member.league_rank();

              while (batchIdx < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
                {
                  const int c_nelmtPerBatch = (batchIdx * nelmtPerBatch + nelmtPerBatch > nelmt) ?
                                                (nelmt - batchIdx * nelmtPerBatch) :
                                                nelmtPerBatch;

                  const Custom::Parallel::
                    FEEvaluationImplTransformToCollocation<dim, fe_degree, n_q_points_1d, Number>
                      fe_eval(team_member,
                              s_shape_values,
                              nullptr, // shape_gradient_collocation -- unused by
                                       // (integrate_)values()
                              nelmtPerBatch,
                              c_nelmtPerBatch,
                              batchIdx,
                              threadIdx,
                              blockSize);

                  // 1. seed the quadrature-point buffer with JxW(q) * 1
                  for (int tid = threadIdx; tid < c_nelmtPerBatch * n_quad_points_total;
                       tid += blockSize)
                    {
                      const int e_local = tid / n_quad_points_total;
                      const int q_local = tid % n_quad_points_total;

                      unsigned int global_cell_index = batchIdx * nelmtPerBatch + e_local;
                      if (cell_range_ids.size() > 0)
                        global_cell_index = cell_range_ids(global_cell_index);

                      s_values[tid] = jxw(q_local, global_cell_index);
                    }
                  team_member.team_barrier();

                  // 2. quadrature points -> dof values (adjoint of the
                  // interpolation transform, weighted by the JxW seeded above)
                  fe_eval.integrate_values(s_values, s_values, s_scratch);

                  // 3. distribute dof values from shared memory to global
                  // memory
                  Custom::Parallel::distribute_local_to_global<dim, n_local_dofs_1d>(team_member,
                                                                                     dof_indices,
                                                                                     cell_range_ids,
                                                                                     s_values,
                                                                                     d_out,
                                                                                     batchIdx,
                                                                                     nelmtPerBatch,
                                                                                     c_nelmtPerBatch,
                                                                                     threadIdx,
                                                                                     blockSize);

                  batchIdx += team_member.league_size();
                }
            };

          Kokkos::parallel_for(
            "compute_rhs_bk3",
            internal::make_team_policy(
              exec, functor, n_batches, n_blocks, threadsPerBlock, shmem_size),
            functor);
        }
      }
    } // namespace internal



    // JxW as a (q, cell) view; default execution-space instance, fenced.
    template <int dim, int fe_degree, int n_q_points_1d, typename Number>
    void
    KokkosRHSAbstracted(const DeviceView<Number> d_shape_values,
                        const Kokkos::View<Number **, MemorySpace::Default::kokkos_space> &d_JxW,
                        DeviceView<Number>                                                 d_out,
                        const DoFIndicesView  dof_indices,
                        const unsigned int    n_cells,
                        const unsigned int    n_blocks          = numbers::invalid_unsigned_int,
                        const unsigned int    threads_per_block = numbers::invalid_unsigned_int,
                        const unsigned int    n_cells_per_batch = numbers::invalid_unsigned_int,
                        const CellRangeIdView cell_range_ids    = CellRangeIdView())
    {
      internal::KokkosRHSAbstractedImpl<dim, fe_degree, n_q_points_1d, Number>(
        ExecutionSpace(),
        d_shape_values,
        internal::JxWPerQuadAndCell<Number>{d_JxW},
        d_out,
        dof_indices,
        n_cells,
        n_blocks,
        threads_per_block,
        n_cells_per_batch,
        cell_range_ids);
      Kokkos::fence();
    }



    // JxW flat per cell ([cell * n_q_points + q]); launched on `exec`, no fence.
    template <int dim, int fe_degree, int n_q_points_1d, typename Number>
    void
    KokkosRHSAbstracted(const ExecutionSpace    &exec,
                        const DeviceView<Number> d_shape_values,
                        const DeviceView<Number> d_JxW,
                        DeviceView<Number>       d_out,
                        const DoFIndicesView     dof_indices,
                        const unsigned int       n_cells,
                        const unsigned int       n_blocks          = numbers::invalid_unsigned_int,
                        const unsigned int       threads_per_block = numbers::invalid_unsigned_int,
                        const unsigned int       n_cells_per_batch = numbers::invalid_unsigned_int,
                        const CellRangeIdView    cell_range_ids    = CellRangeIdView())
    {
      internal::KokkosRHSAbstractedImpl<dim, fe_degree, n_q_points_1d, Number>(
        exec,
        d_shape_values,
        internal::JxWPerCell<Number>{d_JxW, Utilities::pow(n_q_points_1d, dim)},
        d_out,
        dof_indices,
        n_cells,
        n_blocks,
        threads_per_block,
        n_cells_per_batch,
        cell_range_ids);
    }



    // Diagonal of the operator KokkosKernelAbstracted() applies: for every
    // cell and every local basis function i the cell operator is applied to
    // the unit vector e_i and entry i of the result is accumulated into
    // d_diagonal. Same launch configuration and scratch layout as
    // KokkosKernelAbstracted(). Launched on `exec`, no fence.
    template <int dim, int fe_degree, int n_q_points_1d, typename Number>
    void
    KokkosDiagonalAbstracted(const ExecutionSpace    &exec,
                             const DeviceView<Number> d_shape_values,
                             const DeviceView<Number> d_co_shape_gradients,
                             const DeviceView<Number> d_G,
                             DeviceView<Number>       d_diagonal,
                             const DoFIndicesView     dof_indices,
                             const unsigned int       n_cells,
                             const unsigned int       n_blocks = numbers::invalid_unsigned_int,
                             const unsigned int threads_per_block = numbers::invalid_unsigned_int,
                             const unsigned int n_cells_per_batch = numbers::invalid_unsigned_int)
    {
      if (n_cells == 0)
        return;

      constexpr int n_quad_points_total = Utilities::pow(n_q_points_1d, dim);
      constexpr int n_local_dofs_1d     = fe_degree + 1;
      constexpr int n_local_dofs_total  = Utilities::pow(n_local_dofs_1d, dim);

      constexpr int shmemPerBlock    = 10800;
      constexpr int n_scratch_arrays = 1 + dim;

      const int nelmt = n_cells;

      // shape values + co-shape gradients + values slot + dim gradients-pool slots
      const auto shmem_bytes = [](const int n_cells_in_batch) {
        return static_cast<std::size_t>(n_local_dofs_1d * n_q_points_1d +
                                        n_q_points_1d * n_q_points_1d +
                                        n_scratch_arrays * n_cells_in_batch *
                                          n_quad_points_total) *
               sizeof(Number);
      };

      const int nelmtPerBatch = internal::clamp_batch_to_scratch(
        std::max(1,
                 ((n_cells_per_batch == numbers::invalid_unsigned_int) ?
                    static_cast<int>(shmemPerBlock / (n_scratch_arrays * n_quad_points_total) /
                                     sizeof(Number)) :
                    static_cast<int>(n_cells_per_batch))),
        shmem_bytes);

      const int n_batches = (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;

      const int threadsPerBlock =
        std::max(1,
                 ((threads_per_block == numbers::invalid_unsigned_int) ?
                    (Utilities::pow(n_q_points_1d, dim - 1) * nelmtPerBatch) :
                    static_cast<int>(threads_per_block)));

      const unsigned int shmem_size = shmem_bytes(nelmtPerBatch);

      // cells of a color are contiguous: no indirection
      const CellRangeIdView cell_range_ids;

      using member_type = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

      auto functor = KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values       = scratch;
          Number *s_co_shape_gradients = s_shape_values + n_q_points_1d * n_local_dofs_1d;

          Number *s_values    = s_co_shape_gradients + n_q_points_1d * n_q_points_1d;
          Number *s_gradients = s_values + nelmtPerBatch * n_quad_points_total;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < n_local_dofs_1d * n_q_points_1d; tid += blockSize)
            s_shape_values[tid] = d_shape_values[tid];

          for (int tid = threadIdx; tid < n_q_points_1d * n_q_points_1d; tid += blockSize)
            s_co_shape_gradients[tid] = d_co_shape_gradients[tid];
          team_member.team_barrier();

          int batchIdx = team_member.league_rank();

          while (batchIdx < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
            {
              const int c_nelmtPerBatch = (batchIdx * nelmtPerBatch + nelmtPerBatch > nelmt) ?
                                            (nelmt - batchIdx * nelmtPerBatch) :
                                            nelmtPerBatch;

              const Custom::Parallel::
                FEEvaluationImplTransformToCollocation<dim, fe_degree, n_q_points_1d, Number>
                  fe_eval(team_member,
                          s_shape_values,
                          s_co_shape_gradients,
                          nelmtPerBatch,
                          c_nelmtPerBatch,
                          batchIdx,
                          threadIdx,
                          blockSize);

              for (int i = 0; i < n_local_dofs_total; ++i)
                {
                  // 1. unit vector e_i on every cell of the batch
                  for (int tid = threadIdx; tid < c_nelmtPerBatch * n_local_dofs_total;
                       tid += blockSize)
                    s_values[tid] = (tid % n_local_dofs_total == i) ? Number(1) : Number(0);
                  team_member.team_barrier();

                  // 2.-5. the pipeline of KokkosKernelAbstracted()
                  fe_eval.evaluate_values(s_values, s_values, s_gradients);
                  fe_eval.evaluate_gradients_and_multiply_symmetric_tensor(d_G,
                                                                           cell_range_ids,
                                                                           s_values,
                                                                           s_gradients);
                  fe_eval.integrate_gradients(s_gradients, s_values);
                  fe_eval.integrate_values(s_values, s_values, s_gradients);

                  // 6. keep entry i of (A_cell e_i)
                  for (int tid = threadIdx; tid < c_nelmtPerBatch; tid += blockSize)
                    {
                      const unsigned int cell_index = batchIdx * nelmtPerBatch + tid;
                      const unsigned int dof_index  = dof_indices(i, cell_index);
                      if (dof_index != numbers::invalid_unsigned_int)
                        Kokkos::atomic_add(&d_diagonal[dof_index],
                                           s_values[tid * n_local_dofs_total + i]);
                    }
                  team_member.team_barrier();
                }

              batchIdx += team_member.league_size();
            }
        };

      Kokkos::parallel_for(
        "compute_diagonal_bk3",
        internal::make_team_policy(
          exec, functor, n_batches, n_blocks, threadsPerBlock, shmem_size),
        functor);
    }



    template <int dim, int nm, int nq, typename Number>
    void
    KokkosKernel(const DeviceView<Number> d_shape_values,
                 const DeviceView<Number> d_co_shape_gradients,
                 const DeviceView<Number> d_G,
                 const DeviceView<Number> d_in,
                 DeviceView<Number>       d_out,
                 const DoFIndicesView     dof_indices,
                 const unsigned int       n_cells,
                 const unsigned int       n_blocks          = numbers::invalid_unsigned_int,
                 const unsigned int       threads_per_block = numbers::invalid_unsigned_int,
                 const unsigned int       n_cells_per_batch = numbers::invalid_unsigned_int,
                 const CellRangeIdView    cell_range_ids    = CellRangeIdView())
    {
      if (n_cells == 0)
        return;

      constexpr int nq_total = Utilities::pow(nq, dim);
      constexpr int nm_total = Utilities::pow(nm, dim);

      // finding the batch size
      constexpr int shmemPerBlock = 10800; // total shared memory used per block (KB)

      constexpr int n_scratch_arrays = 1 + dim;

      if (cell_range_ids.size() > 0)
        AssertDimension(cell_range_ids.size(), n_cells);

      const int nelmt = n_cells;

      const int nelmtPerBatch = std::max(
        1,
        ((n_cells_per_batch == numbers::invalid_unsigned_int) ?
           static_cast<int>(shmemPerBlock / (n_scratch_arrays * nq_total) / sizeof(Number)) :
           static_cast<int>(n_cells_per_batch)));


      const int numBlocks = std::max(1,
                                     ((n_blocks == numbers::invalid_unsigned_int) ?
                                        ((nelmt + nelmtPerBatch - 1) / nelmtPerBatch / 2) :
                                        static_cast<int>(n_blocks)));

      const int threadsPerBlock = std::max(1,
                                           ((threads_per_block == numbers::invalid_unsigned_int) ?
                                              (Utilities::pow(nq, dim - 1) * nelmtPerBatch) :
                                              static_cast<int>(threads_per_block)));

      {
        const int ssize = nm * nq + // shape values
                          nq * nq + // co-shape gradients
                          n_scratch_arrays * nelmtPerBatch *
                            nq_total; // working scratch arrays: s_wsp0, s_wsp1, rqr, rqs, rqt

        const unsigned int shmem_size = ssize * sizeof(Number);

        typedef Kokkos::TeamPolicy<>::member_type member_type;
        Kokkos::TeamPolicy<>                      policy(numBlocks, threadsPerBlock);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

        Kokkos::parallel_for(
          policy, KOKKOS_LAMBDA(member_type team_member) {
            Number r_p[nq];
            Number r_q[nq];
            Number r_r[nq];

            Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

            Number *s_shape_values       = scratch;
            Number *s_co_shape_gradients = s_shape_values + nq * nm;

            Number *s_wsp0 = s_co_shape_gradients + nq * nq;
            Number *s_wsp1 = s_wsp0 + nelmtPerBatch * nq_total;

            Number *s_rqr = s_wsp1 + nelmtPerBatch * nq_total;
            Number *s_rqs;
            if (dim == 2)
              s_rqs = s_wsp1;
            else
              s_rqs = s_rqr + nelmtPerBatch * nq_total;
            Number *s_rqt;
            if (dim == 3)
              s_rqt = s_wsp0;

            const int threadIdx = team_member.team_rank();
            const int blockSize = team_member.team_size();

            // copy to shared memory
            for (int tid = threadIdx; tid < nm * nq; tid += blockSize)
              {
                s_shape_values[tid] = d_shape_values[tid];
              }

            for (int tid = threadIdx; tid < nq * nq; tid += blockSize)
              {
                s_co_shape_gradients[tid] = d_co_shape_gradients[tid];
              }
            team_member.team_barrier();

            /*
            Interpolate to GL nodes
            */

            // element batch iteration
            int eb = team_member.league_rank();

            while (eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
              {
                // current nelmtPerBatch (edge case, last batch size can be
                // less)
                const int c_nelmtPerBatch = (eb * nelmtPerBatch + nelmtPerBatch > nelmt) ?
                                              (nelmt - eb * nelmtPerBatch) :
                                              nelmtPerBatch;

                {
                  // step-1 : Copy from in to the scratch values
                  {
                    constexpr int co_dimension_size = Utilities::pow(nm, dim - 1);

                    for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                         tid += blockSize)
                      {
                        const int e = tid / co_dimension_size;

                        unsigned int global_cell_index = eb * nelmtPerBatch + e;

                        if (cell_range_ids.size() > 0)
                          global_cell_index = cell_range_ids(global_cell_index);

                        if (dim == 2)
                          {
                            const int i = tid % nm;

                            for (int j = 0; j < nm; ++j)
                              {
                                // Calculate the flat local index within the 3D
                                // element
                                const int local_idx = j * nm + i;

                                // Fetch the global DoF index
                                const unsigned int dof_index =
                                  dof_indices(local_idx, global_cell_index);

                                // The index in the batched shared memory array
                                const int shared_idx = e * nm_total + local_idx;

                                if (dof_index == numbers::invalid_unsigned_int)
                                  s_wsp0[shared_idx] = 0;
                                else
                                  s_wsp0[shared_idx] = d_in[dof_index];
                              }
                          }
                        else if (dim == 3)
                          {
                            const int j = (tid % co_dimension_size) / nm;
                            const int i = tid % nm;

                            for (int k = 0; k < nm; ++k)
                              {
                                // Calculate the flat local index within the 3D
                                // element
                                const int local_idx = k * nm * nm + j * nm + i;

                                // Fetch the global DoF index
                                const unsigned int dof_index =
                                  dof_indices(local_idx, global_cell_index);

                                // The index in the batched shared memory array
                                const int shared_idx = e * nm_total + local_idx;

                                if (dof_index == numbers::invalid_unsigned_int)
                                  s_wsp0[shared_idx] = 0;
                                else
                                  s_wsp0[shared_idx] = d_in[dof_index];
                              }
                          }
                      }
                  }
                  team_member.team_barrier();
                }

                // step-2 : direction 0
                {
                  constexpr int co_dimension_size = Utilities::pow(nm, dim - 1);

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      const int e = tid / co_dimension_size;

                      if (dim == 2)
                        {
                          const int j = tid % nm;

                          for (int i = 0; i < nm; ++i)
                            {
                              r_p[i] = s_wsp0[e * nm * nm + j * nm + i];
                            }

                          for (int p = 0; p < nq; ++p)
                            {
                              Number tmp = 0.0;

                              for (int i = 0; i < nm; ++i)
                                {
                                  tmp += s_shape_values[i * nq + p] * r_p[i];
                                }

                              s_wsp1[e * nq * nm + j * nq + p] = tmp;
                            }
                        }
                      else if (dim == 3)
                        {
                          const int k = (tid % co_dimension_size) / nm;
                          const int j = tid % nm;

                          for (int i = 0; i < nm; ++i)
                            {
                              r_p[i] = s_wsp0[e * nm * nm * nm + k * nm * nm + j * nm + i];
                            }

                          for (int p = 0; p < nq; ++p)
                            {
                              Number tmp = 0.0;

                              for (int i = 0; i < nm; ++i)
                                {
                                  tmp += s_shape_values[i * nq + p] * r_p[i];
                                }

                              s_wsp1[e * nq * nm * nm + k * nq * nm + j * nq + p] = tmp;
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                // step-3 : direction 1
                {
                  constexpr int co_dimension_size = nq * Utilities::pow(nm, dim - 2);

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      const int e = tid / co_dimension_size;

                      if (dim == 2)
                        {
                          const int p = tid % nq;

                          for (int j = 0; j < nm; ++j)
                            {
                              r_p[j] = s_wsp1[e * nq * nm + j * nq + p];
                            }

                          for (int q = 0; q < nq; ++q)
                            {
                              Number tmp = 0.0;

                              for (int j = 0; j < nm; ++j)
                                {
                                  tmp += s_shape_values[j * nq + q] * r_p[j];
                                }

                              s_wsp0[e * nq * nq + q * nq + p] = tmp;
                            }
                        }
                      else if (dim == 3)
                        {
                          const int k = (tid % co_dimension_size) / nq;
                          const int p = tid % nq;

                          for (int j = 0; j < nm; ++j)
                            {
                              r_p[j] = s_wsp1[e * nq * nm * nm + k * nq * nm + j * nq + p];
                            }

                          for (int q = 0; q < nq; ++q)
                            {
                              Number tmp = 0.0;

                              for (int j = 0; j < nm; ++j)
                                {
                                  tmp += s_shape_values[j * nq + q] * r_p[j];
                                }

                              s_wsp0[e * nq * nq * nm + k * nq * nq + q * nq + p] = tmp;
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                // step-4 : direction 2
                if (dim == 3)
                  {
                    constexpr int co_dimension_size = Utilities::pow(nq, dim - 1);

                    for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                         tid += blockSize)
                      {
                        int e = tid / co_dimension_size;

                        int q = (tid % co_dimension_size) / nq;
                        int p = tid % nq;

                        for (int k = 0; k < nm; ++k)
                          {
                            r_p[k] = s_wsp0[e * nq * nq * nm + k * nq * nq + q * nq + p];
                          }
                        for (int r = 0; r < nq; ++r)
                          {
                            Number tmp = 0.0;

                            for (int k = 0; k < nm; ++k)
                              {
                                tmp += s_shape_values[k * nq + r] * r_p[k];
                              }

                            s_wsp1[e * nq * nq * nq + r * nq * nq + q * nq + p] = tmp;
                          }
                      }
                    team_member.team_barrier();
                  }

                // step-5: evaluate gradients and apply geometric factors
                {
                  constexpr int co_dimension_size = Utilities::pow(nq, dim - 1);

                  constexpr int symmetric_tensor_dimension = (dim * (dim + 1)) / 2;

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      int e = tid / (co_dimension_size);

                      unsigned int global_cell_index = eb * nelmtPerBatch + e;

                      if (cell_range_ids.size() > 0)
                        global_cell_index = cell_range_ids(global_cell_index);

                      const std::size_t g_base = static_cast<std::size_t>(global_cell_index) *
                                                 symmetric_tensor_dimension * nq_total;

                      if (dim == 2)
                        {
                          const int p = tid % nq;

                          // copy to register
                          for (int n = 0; n < nq; n++)
                            {
                              r_p[n] = s_co_shape_gradients[n * nq + p];
                              r_q[n] = s_wsp0[e * nq * nq + n * nq + p];
                            }

                          Number Grr, Grs, Gss;
                          Number qr, qs;

                          for (int q = 0; q < nq; ++q)
                            {
                              qr = 0;
                              qs = 0;

                              // Load Geometric Factors, coalesced access
                              Grr = d_G[g_base + 0 * nq_total + q * nq + p];

                              Grs = d_G[g_base + 1 * nq_total + q * nq + p];

                              Gss = d_G[g_base + 2 * nq_total + q * nq + p];

                              // Multiply by D
                              for (int n = 0; n < nq; n++)
                                {
                                  qr += r_p[n] * s_wsp0[e * nq * nq + q * nq + n];
                                  qs += s_co_shape_gradients[n * nq + q] * r_q[n];
                                }

                              // Apply chain rule
                              s_rqr[e * nq * nq + q * nq + p] = Grr * qr + Grs * qs;

                              s_rqs[e * nq * nq + q * nq + p] = Grs * qr + Gss * qs;
                            }
                        }
                      else if (dim == 3)
                        {
                          const int q = tid % (co_dimension_size) / nq;
                          const int p = tid % nq;

                          // copy to register
                          for (int n = 0; n < nq; n++)
                            {
                              r_p[n] = s_co_shape_gradients[n * nq + p];
                              r_q[n] = s_co_shape_gradients[n * nq + q];
                              r_r[n] = s_wsp1[e * nq * nq * nq + n * nq * nq + q * nq + p];
                            }

                          Number Grr, Grs, Grt, Gss, Gst, Gtt;
                          Number qr, qs, qt;

                          for (int r = 0; r < nq; ++r)
                            {
                              qr = 0;
                              qs = 0;
                              qt = 0;

                              // Load Geometric Factors, coalesced access
                              Grr = d_G[g_base + 0 * nq_total + r * nq * nq + q * nq + p];

                              Grs = d_G[g_base + 1 * nq_total + r * nq * nq + q * nq + p];

                              Grt = d_G[g_base + 2 * nq_total + r * nq * nq + q * nq + p];

                              Gss = d_G[g_base + 3 * nq_total + r * nq * nq + q * nq + p];

                              Gst = d_G[g_base + 4 * nq_total + r * nq * nq + q * nq + p];

                              Gtt = d_G[g_base + 5 * nq_total + r * nq * nq + q * nq + p];

                              // Multiply by D
                              for (int n = 0; n < nq; n++)
                                {
                                  qr +=
                                    r_p[n] * s_wsp1[e * nq * nq * nq + r * nq * nq + q * nq + n];
                                  qs +=
                                    r_q[n] * s_wsp1[e * nq * nq * nq + r * nq * nq + n * nq + p];
                                  qt += s_co_shape_gradients[n * nq + r] * r_r[n];
                                }

                              // Apply chain rule
                              s_rqr[e * nq * nq * nq + r * nq * nq + q * nq + p] =
                                Grr * qr + Grs * qs + Grt * qt;

                              s_rqs[e * nq * nq * nq + r * nq * nq + q * nq + p] =
                                Grs * qr + Gss * qs + Gst * qt;

                              s_rqt[e * nq * nq * nq + r * nq * nq + q * nq + p] =
                                Grt * qr + Gst * qs + Gtt * qt;
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                // step-6: integrate gradients
                {
                  constexpr int co_dimension_size = Utilities::pow(nq, dim - 1);

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      int e = tid / co_dimension_size;

                      if (dim == 2)
                        {
                          const int p = tid % nq;

                          // copy to register
                          for (int n = 0; n < nq; n++)
                            {
                              r_p[n] = s_co_shape_gradients[p * nq + n];
                              r_q[n] = s_rqs[e * nq * nq + n * nq + p];
                            }

                          for (int q = 0; q < nq; ++q)
                            {
                              Number tmp0 = 0;

                              for (int n = 0; n < nq; ++n)
                                tmp0 += s_rqr[e * nq * nq + q * nq + n] * r_p[n];

                              for (int n = 0; n < nq; ++n)
                                tmp0 += r_q[n] * s_co_shape_gradients[q * nq + n];

                              s_wsp0[e * nq * nq + q * nq + p] = tmp0;
                            }
                        }
                      else if (dim == 3)
                        {
                          const int q = (tid % co_dimension_size) / nq;
                          const int p = tid % nq;

                          // copy to register
                          for (int n = 0; n < nq; n++)
                            {
                              r_p[n] = s_co_shape_gradients[p * nq + n];
                              r_q[n] = s_co_shape_gradients[q * nq + n];

                              r_r[n] = s_rqt[e * nq * nq * nq + n * nq * nq + q * nq + p];
                            }

                          for (int r = 0; r < nq; ++r)
                            {
                              Number tmp0 = 0;

                              for (int n = 0; n < nq; ++n)
                                tmp0 += s_rqr[e * nq * nq * nq + r * nq * nq + q * nq + n] * r_p[n];

                              for (int n = 0; n < nq; ++n)
                                tmp0 += s_rqs[e * nq * nq * nq + r * nq * nq + n * nq + p] * r_q[n];

                              for (int n = 0; n < nq; ++n)
                                tmp0 += r_r[n] * s_co_shape_gradients[r * nq + n];

                              s_wsp1[e * nq * nq * nq + r * nq * nq + q * nq + p] = tmp0;
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                /*
                Interpolate to GLL nodes
                */

                // step-7 : direction 2
                if (dim == 3)
                  {
                    constexpr int co_dimension_size = Utilities::pow(nq, dim - 1);

                    for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                         tid += blockSize)
                      {
                        const int e = tid / co_dimension_size;

                        const int q = (tid % co_dimension_size) / nq;
                        const int p = tid % nq;

                        for (int r = 0; r < nq; ++r)
                          {
                            r_p[r] = s_wsp1[e * nq * nq * nq + r * nq * nq + q * nq + p];
                          }

                        for (int k = 0; k < nm; ++k)
                          {
                            Number tmp = 0.0;

                            for (int r = 0; r < nq; ++r)
                              {
                                tmp += s_shape_values[k * nq + r] * r_p[r];
                              }

                            s_wsp0[e * nq * nq * nm + k * nq * nq + q * nq + p] = tmp;
                          }
                      }
                    team_member.team_barrier();
                  }

                // step-8 : direction 1
                {
                  constexpr int co_dimension_size = nq * Utilities::pow(nm, dim - 2);

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      const int e = tid / co_dimension_size;
                      if (dim == 2)
                        {
                          const int p = tid % nq;

                          for (int q = 0; q < nq; ++q)
                            {
                              r_p[q] = s_wsp0[e * nq * nq + q * nq + p];
                            }

                          for (int j = 0; j < nm; ++j)
                            {
                              Number tmp = 0.0;

                              for (int q = 0; q < nq; ++q)
                                {
                                  tmp += s_shape_values[j * nq + q] * r_p[q];
                                }
                              s_wsp1[e * nq * nm + j * nq + p] = tmp;
                            }
                        }
                      else if (dim == 3)
                        {
                          const int k = (tid % co_dimension_size) / nq;
                          const int p = tid % nq;

                          for (int q = 0; q < nq; ++q)
                            {
                              r_p[q] = s_wsp0[e * nq * nq * nm + k * nq * nq + q * nq + p];
                            }

                          for (int j = 0; j < nm; ++j)
                            {
                              Number tmp = 0.0;

                              for (int q = 0; q < nq; ++q)
                                {
                                  tmp += s_shape_values[j * nq + q] * r_p[q];
                                }
                              s_wsp1[e * nq * nm * nm + k * nq * nm + j * nq + p] = tmp;
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                // step-9 : direction 0
                {
                  constexpr int co_dimension_size = Utilities::pow(nm, dim - 1);

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      const int e = tid / co_dimension_size;

                      if (dim == 2)
                        {
                          const int j = tid % nm;

                          for (int p = 0; p < nq; ++p)
                            {
                              r_p[p] = s_wsp1[e * nq * nm + j * nq + p];
                            }

                          for (int i = 0; i < nm; ++i)
                            {
                              Number tmp = 0.0;
                              for (int p = 0; p < nq; ++p)
                                {
                                  tmp += s_shape_values[i * nq + p] * r_p[p];
                                }
                              s_wsp0[e * nm * nm + j * nm + i] = tmp;
                            }
                        }
                      else if (dim == 3)
                        {
                          const int k = (tid % co_dimension_size) / nm;
                          const int j = tid % nm;

                          for (int p = 0; p < nq; ++p)
                            {
                              r_p[p] = s_wsp1[e * nq * nm * nm + k * nq * nm + j * nq + p];
                            }

                          for (int i = 0; i < nm; ++i)
                            {
                              Number tmp = 0.0;
                              for (int p = 0; p < nq; ++p)
                                {
                                  tmp += s_shape_values[i * nq + p] * r_p[p];
                                }
                              s_wsp0[e * nm * nm * nm + k * nm * nm + j * nm + i] = tmp;
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                // step-10 : Copy wsp0 (result) back to global out vector
                {
                  constexpr int co_dimension_size = Utilities::pow(nm, dim - 1);

                  for (int tid = threadIdx; tid < c_nelmtPerBatch * co_dimension_size;
                       tid += blockSize)
                    {
                      const int e = tid / co_dimension_size;

                      unsigned int global_cell_index = eb * nelmtPerBatch + e;

                      if (cell_range_ids.size() > 0)
                        global_cell_index = cell_range_ids(global_cell_index);

                      if (dim == 2)
                        {
                          const int i = tid % nm;

                          for (int j = 0; j < nm; ++j)
                            {
                              const int local_idx = j * nm + i;

                              // Find where this node lives in the global 'd_out'
                              // vector
                              const unsigned int dof_index =
                                dof_indices(local_idx, global_cell_index);

                              // The index in our batched shared memory result
                              const int shared_idx = e * nm_total + local_idx;

                              if (dof_index != numbers::invalid_unsigned_int)
                                {
                                  // CRITICAL: Use atomic_add because elements share
                                  // nodes!
                                  Kokkos::atomic_add(&d_out[dof_index], s_wsp0[shared_idx]);
                                }
                            }
                        }
                      else if (dim == 3)
                        {
                          const int j = (tid % co_dimension_size) / nm;
                          const int i = tid % nm;

                          for (int k = 0; k < nm; ++k)
                            {
                              const int local_idx = k * nm * nm + j * nm + i;

                              // Find where this node lives in the global 'd_out'
                              // vector
                              const unsigned int dof_index =
                                dof_indices(local_idx, global_cell_index);

                              // The index in our batched shared memory result
                              const int shared_idx = e * nm_total + local_idx;

                              if (dof_index != numbers::invalid_unsigned_int)
                                {
                                  // CRITICAL: Use atomic_add because elements share
                                  // nodes!
                                  Kokkos::atomic_add(&d_out[dof_index], s_wsp0[shared_idx]);
                                }
                            }
                        }
                    }
                  team_member.team_barrier();
                }

                eb += team_member.league_size();
              }
          });

        Kokkos::fence();
      }
    }

    // template <int dim, int n_local_dofs_1d, int n_q_points_1d, typename Number>
    // void
    // KokkosKernel_1D_Block(const DeviceView<Number> shape_values_device,
    //                       const DeviceView<Number> co_shape_gradients_device,
    //                       const DeviceView<Number> G_device,
    //                       const DeviceView<Number> in_device,
    //                       DeviceView<Number>       out_device,
    //                       const DoFIndicesView     dof_indices,
    //                       const unsigned int       n_cells,
    //                       unsigned int             numThreads      =
    //                       numbers::invalid_unsigned_int, unsigned int             threadsPerBlock
    //                       = numbers::invalid_unsigned_int, const CellRangeIdView cell_range_ids
    //                       = CellRangeIdView())

    // {
    //   if (n_cells == 0)
    //     return;

    //   constexpr unsigned n_q_points_total   = Utilities::pow(n_q_points_1d, dim);
    //   constexpr unsigned n_local_dofs_total = Utilities::pow(n_local_dofs_1d, dim);

    //   const int nelmt = n_cells;

    //   if (numThreads == numbers::invalid_unsigned_int)
    //     numThreads = nelmt * n_q_points_total / 2;

    //   if (threadsPerBlock == numbers::invalid_unsigned_int)
    //     threadsPerBlock = n_q_points_total;

    //   unsigned int numBlocks = numThreads / (std::min(n_q_points_total, threadsPerBlock));
    //   if (numBlocks == 0)
    //     numBlocks = 1;

    //   {
    //     const unsigned int scratch_pad_size = 5 * n_q_points_total; // working scratch arrays:
    //                                                                 // s_wsp0, s_wsp1, rqr,rqq,
    //                                                                 rqt

    //     unsigned int ssize = n_local_dofs_1d * n_q_points_1d + // shape values
    //                          n_q_points_1d * n_q_points_1d +   // co-shape gradients
    //                          scratch_pad_size;                 // at most 5 tmp arrays

    //     const unsigned int shmem_size = ssize * sizeof(Number);

    //     typedef Kokkos::TeamPolicy<>::member_type member_type;
    //     Kokkos::TeamPolicy<>                      policy(numBlocks, threadsPerBlock);
    //     policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

    //     Kokkos::parallel_for(
    //       policy, KOKKOS_LAMBDA(member_type team_member) {
    //         Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

    //         Number *shape_values_scratch = scratch;
    //         Number *co_shape_gradients_scratch =
    //           shape_values_scratch + n_q_points_1d * n_local_dofs_1d;

    //         Number *s_wsp0 = co_shape_gradients_scratch + n_q_points_1d * n_q_points_1d;
    //         Number *s_wsp1 = s_wsp0 + n_q_points_total;

    //         Number *rqr = s_wsp1 + n_q_points_total;
    //         Number *rqs = rqr + n_q_points_total;
    //         Number *rqt = rqs + n_q_points_total;

    //         const unsigned int threadIdx = team_member.team_rank();
    //         const unsigned int blockSize = team_member.team_size();


    //         // copy to shared memory
    //         {
    //           for (unsigned int tid = threadIdx; tid < n_local_dofs_1d * n_q_points_1d;
    //                tid += blockSize)
    //             {
    //               shape_values_scratch[tid] = shape_values_device[tid];
    //             }

    //           for (unsigned int tid = threadIdx; tid < n_q_points_1d * n_q_points_1d;
    //                tid += blockSize)
    //             {
    //               co_shape_gradients_scratch[tid] = co_shape_gradients_device[tid];
    //             }
    //         }

    //         // std::cout << "BK3 kernel shape_values:";
    //         // for (unsigned int i = 0; i < n_local_dofs_1d * n_q_points_1d;
    //         // ++i)
    //         //   std::cout << shape_values_device(i) << " ";
    //         // std::cout << std::endl << std::endl;

    //         // std::cout << "BK3 kernel shape_grads:";
    //         // for (unsigned int i = 0; i < n_local_dofs_1d * n_q_points_1d;
    //         // ++i)
    //         //   std::cout << co_shape_gradients_device(i) << " ";
    //         // std::cout << std::endl << std::endl;


    //         // std::cout << "BK3 kernel G_device:";
    //         // for (unsigned int i = 0; i < G_device.size(); ++i)
    //         //   std::cout << G_device(i) << " ";
    //         // std::cout << std::endl << std::endl;


    //         team_member.team_barrier();

    //         /*
    //         Interpolate to GL nodes
    //         */

    //         unsigned int cell_index = team_member.league_rank();

    //         while (cell_index < nelmt)
    //           {
    //             unsigned int cell_id = cell_index;

    //             if (cell_range_ids.size() > 0)
    //               cell_id = cell_range_ids(cell_index);

    //             // std::cout << "cell_id: " << cell_id << std::endl;

    //             team_member.team_barrier();
    //             {
    //               // step-1 : Copy from in to the scratch values
    //               for (unsigned int tid = threadIdx; tid < n_local_dofs_total; tid += blockSize)
    //                 {
    //                   const unsigned int dof_index = dof_indices(tid, cell_index);

    //                   if (dof_index == numbers::invalid_unsigned_int)
    //                     s_wsp0[tid] = 0;
    //                   else
    //                     s_wsp0[tid] = in_device[dof_index];
    //                 }
    //             }
    //             team_member.team_barrier();

    //             // std::cout << "BK3 kernel cell_id = " << cell_id << ": ";
    //             // for (unsigned int i = 0; i < n_local_dofs_total; ++i)
    //             //   std::cout << s_wsp0(i) << " ";
    //             // std::cout << std::endl << std::endl;


    //             if constexpr (dim == 3)
    //               {
    //                 // step-2 : direction 0
    //                 for (unsigned int tid = threadIdx;
    //                      tid < n_q_points_1d * n_local_dofs_1d * n_local_dofs_1d;
    //                      tid += blockSize)
    //                   {
    //                     const int p = tid / (n_local_dofs_1d * n_local_dofs_1d);
    //                     const int j = (tid % (n_local_dofs_1d * n_local_dofs_1d)) /
    //                     n_local_dofs_1d; const int k = tid % n_local_dofs_1d;

    //                     Number sum = 0.0;
    //                     for (unsigned int i = 0; i < n_local_dofs_1d; ++i)
    //                       {
    //                         sum += s_wsp0[k * n_local_dofs_1d * n_local_dofs_1d +
    //                                       j * n_local_dofs_1d + i] *
    //                                shape_values_scratch[i * n_q_points_1d + p];
    //                       }
    //                     s_wsp1[k * n_q_points_1d * n_local_dofs_1d + j * n_q_points_1d + p] =
    //                     sum;
    //                   }
    //                 team_member.team_barrier();

    //                 // step-3 : direction 1
    //                 for (unsigned int tid = threadIdx;
    //                      tid < n_q_points_1d * n_q_points_1d * n_local_dofs_1d;
    //                      tid += blockSize)
    //                   {
    //                     const int i = tid / (n_q_points_1d * n_local_dofs_1d);
    //                     const int q = (tid % (n_q_points_1d * n_local_dofs_1d)) /
    //                     n_local_dofs_1d; const int k = tid % n_local_dofs_1d;

    //                     Number sum = 0.0;
    //                     for (unsigned int j = 0; j < n_local_dofs_1d; j++)
    //                       {
    //                         sum +=
    //                           s_wsp1[k * n_q_points_1d * n_local_dofs_1d + j * n_q_points_1d + i]
    //                           * shape_values_scratch[j * n_q_points_1d + q];
    //                       }

    //                     s_wsp0[k * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + i] = sum;
    //                   }
    //                 team_member.team_barrier();

    //                 // step-4 : direction 2
    //                 for (unsigned int tid = threadIdx;
    //                      tid < n_q_points_1d * n_q_points_1d * n_q_points_1d;
    //                      tid += blockSize)
    //                   {
    //                     const int i = tid / (n_q_points_1d * n_q_points_1d);
    //                     const int j = (tid % (n_q_points_1d * n_q_points_1d)) / n_q_points_1d;
    //                     const int r = tid % n_q_points_1d;

    //                     Number sum = 0.0;
    //                     for (unsigned int k = 0; k < n_local_dofs_1d; ++k)
    //                       {
    //                         sum +=
    //                           s_wsp0[k * n_q_points_1d * n_q_points_1d + j * n_q_points_1d + i] *
    //                           shape_values_scratch[k * n_q_points_1d + r];
    //                       }
    //                     s_wsp1[r * n_q_points_1d * n_q_points_1d + j * n_q_points_1d + i] = sum;
    //                   }
    //                 team_member.team_barrier();
    //               }

    //             // std::cout << "BK3 kernel cell_id = " << cell_id << ": ";
    //             // for (unsigned int i = 0; i < n_local_dofs_total; ++i)
    //             //   std::cout << s_wsp1(i) << " ";
    //             // std::cout << std::endl << std::endl;

    //             // Geometric vals
    //             Number        Grr, Grs, Grt, Gss, Gst, Gtt;
    //             Number        qr, qs, qt;
    //             constexpr int symmetric_tensor_dimension = (dim * (dim + 1)) / 2;

    //             // std::cout << "BK3 kernel cell_id = " << cell_id << ": "
    //             //           << std::endl;

    //             for (unsigned int tid = threadIdx;
    //                  tid < n_q_points_1d * n_q_points_1d * n_q_points_1d;
    //                  tid += blockSize)
    //               {
    //                 const int p = tid / (n_q_points_1d * n_q_points_1d);
    //                 const int q = (tid % (n_q_points_1d * n_q_points_1d)) / n_q_points_1d;
    //                 const int r = tid % n_q_points_1d;

    //                 qr = 0;
    //                 qs = 0;
    //                 qt = 0;

    //                 // step-5 : Load Geometric Factors, coalesced access
    //                 Grr = G_device[cell_index * symmetric_tensor_dimension * n_q_points_total +
    //                                0 * n_q_points_total + p * n_q_points_1d * n_q_points_1d +
    //                                q * n_q_points_1d + r];
    //                 Grs = G_device[cell_index * symmetric_tensor_dimension * n_q_points_total +
    //                                1 * n_q_points_total + p * n_q_points_1d * n_q_points_1d +
    //                                q * n_q_points_1d + r];
    //                 Grt = G_device[cell_index * symmetric_tensor_dimension * n_q_points_total +
    //                                2 * n_q_points_total + p * n_q_points_1d * n_q_points_1d +
    //                                q * n_q_points_1d + r];
    //                 Gss = G_device[cell_index * symmetric_tensor_dimension * n_q_points_total +
    //                                3 * n_q_points_total + p * n_q_points_1d * n_q_points_1d +
    //                                q * n_q_points_1d + r];
    //                 Gst = G_device[cell_index * symmetric_tensor_dimension * n_q_points_total +
    //                                4 * n_q_points_total + p * n_q_points_1d * n_q_points_1d +
    //                                q * n_q_points_1d + r];
    //                 Gtt = G_device[cell_index * symmetric_tensor_dimension * n_q_points_total +
    //                                5 * n_q_points_total + p * n_q_points_1d * n_q_points_1d +
    //                                q * n_q_points_1d + r];

    //                 // step-6 : Multiply by D
    //                 for (unsigned int n = 0; n < n_q_points_1d; n++)
    //                   {
    //                     qr += s_wsp1[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + n] *
    //                           co_shape_gradients_scratch[n * n_q_points_1d + p];
    //                   }

    //                 for (unsigned int n = 0; n < n_q_points_1d; n++)
    //                   {
    //                     qs += s_wsp1[r * n_q_points_1d * n_q_points_1d + n * n_q_points_1d + p] *
    //                           co_shape_gradients_scratch[n * n_q_points_1d + q];
    //                   }

    //                 for (unsigned int n = 0; n < n_q_points_1d; n++)
    //                   {
    //                     qt += s_wsp1[n * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p] *
    //                           co_shape_gradients_scratch[n * n_q_points_1d + r];
    //                   }

    //                 // std::cout << "BK3 kernel cell_id = " << cell_id << ": ";
    //                 // std::cout << qt << " " << qs << " " << qr << " ";
    //                 // std::cout << std::endl << std::endl;

    //                 // step-7 : Apply chain rule
    //                 rqr[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p] =
    //                   Grr * qr + Grs * qs + Grt * qt;
    //                 rqs[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p] =
    //                   Grs * qr + Gss * qs + Gst * qt;
    //                 rqt[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p] =
    //                   Grt * qr + Gst * qs + Gtt * qt;
    //               }
    //             team_member.team_barrier();


    //             // std::cout << "BK3 kernel cell_id = " << cell_id << ": "
    //             //           << std::endl
    //             //           << std::endl;

    //             // for (unsigned int tid = 0;
    //             //      tid < n_q_points_1d * n_q_points_1d * n_q_points_1d;
    //             //      tid += 1)
    //             //   {
    //             //     // std::cout << qt << " " << qs << " " << qr << " ";
    //             //     std::cout << rqr[tid] << " " << rqs[tid] << " " <<
    //             //     rqt[tid]
    //             //               << " ";

    //             //     std::cout << std::endl << std::endl;
    //             //   }



    //             // step-8 : Compute out vector in GL nodes
    //             for (unsigned int tid = threadIdx;
    //                  tid < n_q_points_1d * n_q_points_1d * n_q_points_1d;
    //                  tid += blockSize)
    //               {
    //                 const int p = tid / (n_q_points_1d * n_q_points_1d);
    //                 const int q = (tid % (n_q_points_1d * n_q_points_1d)) / n_q_points_1d;
    //                 const int r = tid % n_q_points_1d;

    //                 Number sum = 0;
    //                 for (unsigned int n = 0; n < n_q_points_1d; ++n)
    //                   sum += rqr[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + n] *
    //                          co_shape_gradients_scratch[p * n_q_points_1d + n];

    //                 for (unsigned int n = 0; n < n_q_points_1d; ++n)
    //                   sum += rqs[r * n_q_points_1d * n_q_points_1d + n * n_q_points_1d + p] *
    //                          co_shape_gradients_scratch[q * n_q_points_1d + n];

    //                 for (unsigned int n = 0; n < n_q_points_1d; ++n)
    //                   sum += rqt[n * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p] *
    //                          co_shape_gradients_scratch[r * n_q_points_1d + n];

    //                 s_wsp1[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p] = sum;
    //               }
    //             team_member.team_barrier();

    //             // std::cout << "BK3 kernel cell_id = " << cell_id << ": ";
    //             // for (unsigned int i = 0; i < n_local_dofs_total; ++i)
    //             //   std::cout << s_wsp1(i) << " ";
    //             // std::cout << std::endl << std::endl;

    //             /*
    //             Interpolate to GLL nodes
    //             */



    //             // step-9 : direction 2
    //             for (unsigned int tid = threadIdx;
    //                  tid < n_q_points_1d * n_q_points_1d * n_local_dofs_1d;
    //                  tid += blockSize)
    //               {
    //                 const int p = tid / (n_q_points_1d * n_local_dofs_1d);
    //                 const int q = (tid % (n_q_points_1d * n_local_dofs_1d)) / n_local_dofs_1d;
    //                 const int k = tid % n_local_dofs_1d;

    //                 Number sum = 0.0;
    //                 for (unsigned int r = 0; r < n_q_points_1d; ++r)
    //                   {
    //                     sum += s_wsp1[r * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p]
    //                     *
    //                            shape_values_scratch[k * n_local_dofs_1d + r];
    //                   }
    //                 s_wsp0[k * n_q_points_1d * n_local_dofs_1d + q * n_q_points_1d + p] = sum;
    //               }
    //             team_member.team_barrier();

    //             // step-10 : direction 1
    //             for (unsigned int tid = threadIdx;
    //                  tid < n_q_points_1d * n_local_dofs_1d * n_local_dofs_1d;
    //                  tid += blockSize)
    //               {
    //                 const int p = tid / (n_local_dofs_1d * n_local_dofs_1d);
    //                 const int j = (tid % (n_local_dofs_1d * n_local_dofs_1d)) / n_local_dofs_1d;
    //                 const int k = tid % n_local_dofs_1d;

    //                 Number sum = 0.0;
    //                 for (unsigned int q = 0; q < n_q_points_1d; q++)
    //                   {
    //                     sum += s_wsp0[k * n_q_points_1d * n_q_points_1d + q * n_q_points_1d + p]
    //                     *
    //                            shape_values_scratch[j * n_q_points_1d + q];
    //                   }
    //                 s_wsp1[k * n_q_points_1d * n_local_dofs_1d + j * n_q_points_1d + p] = sum;
    //               }
    //             team_member.team_barrier();

    //             // step-11 : direction 0
    //             for (unsigned int tid = threadIdx;
    //                  tid < n_local_dofs_1d * n_local_dofs_1d * n_local_dofs_1d;
    //                  tid += blockSize)
    //               {
    //                 const int i = tid / (n_local_dofs_1d * n_local_dofs_1d);
    //                 const int j = (tid % (n_local_dofs_1d * n_local_dofs_1d)) / n_local_dofs_1d;
    //                 const int k = tid % n_local_dofs_1d;

    //                 Number sum = 0.0;
    //                 for (unsigned int p = 0; p < n_q_points_1d; ++p)
    //                   {
    //                     sum += s_wsp1[k * n_q_points_1d * n_local_dofs_1d + j * n_q_points_1d +
    //                     p] *
    //                            shape_values_scratch[i * n_q_points_1d + p];
    //                   }
    //                 s_wsp0[k * n_local_dofs_1d * n_local_dofs_1d + j * n_local_dofs_1d + i] =
    //                 sum;
    //               }
    //             team_member.team_barrier();

    //             // step-12 : Copy wsp0 to out
    //             for (unsigned int tid = threadIdx; tid < n_local_dofs_total; tid += blockSize)
    //               {
    //                 const unsigned int dof_index = dof_indices(tid, cell_index);

    //                 if (dof_index != numbers::invalid_unsigned_int)
    //                   Kokkos::atomic_add(&out_device[dof_index], s_wsp0[tid]);
    //               }
    //             team_member.team_barrier();

    //             cell_index += team_member.league_size();
    //           }
    //       });
    //     Kokkos::fence();
    //   }
    // }

  } // namespace Parallel
} // namespace BK3

DEAL_II_NAMESPACE_CLOSE

#endif