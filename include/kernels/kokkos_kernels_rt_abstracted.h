#ifndef kokkos_kernels_rt_abstracted_h
#define kokkos_kernels_rt_abstracted_h

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include <cstddef>

#include "kernels/laplace_dg_kokkos_kernels_abstracted.h"
#include "matrix_free/portable_tensor_product_kernels.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace RT
  {
    using Custom::Parallel::DeviceView;
    using Custom::Parallel::DoFIndicesView;

    // Gather the dof values of a batch of cells, component c at
    // values + c * slot, constrained entries as zero.
    template <int dim, int n_dofs_per_component, typename Number>
    DEAL_II_HOST_DEVICE inline void
    read_dof_values(const Custom::Parallel::TeamHandle &team_member,
                    const DoFIndicesView               &dof_indices,
                    const DeviceView<Number>           &vector_in,
                    Number                             *values,
                    const int                           slot,
                    const int                           first_cell,
                    const int                           n_cells_in_batch,
                    const int                           thread_id,
                    const int                           block_size)
    {
      for (int tid = thread_id; tid < n_cells_in_batch * n_dofs_per_component; tid += block_size)
        for (int c = 0; c < dim; ++c)
          {
            const unsigned int dof_index =
              dof_indices(c * n_dofs_per_component + tid % n_dofs_per_component,
                          first_cell + tid / n_dofs_per_component);

            values[c * slot + tid] =
              (dof_index == numbers::invalid_unsigned_int) ? Number(0) : vector_in[dof_index];
          }

      team_member.team_barrier();
    }



    // Add the dof values of a batch of cells; atomic, the face dofs are
    // shared with the neighbors.
    template <int dim, int n_dofs_per_component, typename Number>
    DEAL_II_HOST_DEVICE inline void
    distribute_dof_values(const Custom::Parallel::TeamHandle &team_member,
                          const DoFIndicesView               &dof_indices,
                          const Number                       *values,
                          const int                           slot,
                          const DeviceView<Number>           &vector_out,
                          const int                           first_cell,
                          const int                           n_cells_in_batch,
                          const int                           thread_id,
                          const int                           block_size)
    {
      for (int tid = thread_id; tid < n_cells_in_batch * n_dofs_per_component; tid += block_size)
        for (int c = 0; c < dim; ++c)
          {
            const unsigned int dof_index =
              dof_indices(c * n_dofs_per_component + tid % n_dofs_per_component,
                          first_cell + tid / n_dofs_per_component);

            if (dof_index != numbers::invalid_unsigned_int)
              Kokkos::atomic_add(&vector_out[dof_index], values[c * slot + tid]);
          }

      team_member.team_barrier();
    }



    // dofs <-> quadrature points of component `component`, in place in
    // `values`; tmp0, tmp1 are scratch of the same size.
    template <int dim, int n_t, int n_q, int component, bool dof_to_quad, typename Number>
    DEAL_II_HOST_DEVICE inline void
    component_values(const Custom::Parallel::TeamHandle &team_member,
                     const Number                       *shape_values_normal,
                     const Number                       *shape_values_tangential,
                     Number                             *values,
                     Number                             *tmp0,
                     Number                             *tmp1,
                     const int                           n_cells_in_batch,
                     const int                           thread_id,
                     const int                           block_size)
    {
      const Custom::Parallel::EvaluatorTensorProductAnisotropic<dim, n_t, n_q, component, Number>
        eval(team_member,
             shape_values_normal,
             shape_values_tangential,
             n_cells_in_batch,
             thread_id,
             block_size);

      if constexpr (dim == 2)
        {
          if constexpr (dof_to_quad)
            {
              eval.template value<0, true, false>(values, tmp0);
              eval.template value<1, true, false>(tmp0, values);
            }
          else
            {
              eval.template value<1, false, false>(values, tmp0);
              eval.template value<0, false, false>(tmp0, values);
            }
        }
      else
        {
          if constexpr (dof_to_quad)
            {
              eval.template value<0, true, false>(values, tmp0);
              eval.template value<1, true, false>(tmp0, tmp1);
              eval.template value<2, true, false>(tmp1, values);
            }
          else
            {
              eval.template value<2, false, false>(values, tmp0);
              eval.template value<1, false, false>(tmp0, tmp1);
              eval.template value<0, false, false>(tmp1, values);
            }
        }
    }



    // All components of a batch of cells between dofs and quadrature points.
    template <int dim, int n_t, int n_q, bool dof_to_quad, typename Number>
    DEAL_II_HOST_DEVICE inline void
    vector_values(const Custom::Parallel::TeamHandle &team_member,
                  const Number                       *shape_values_normal,
                  const Number                       *shape_values_tangential,
                  Number                             *values,
                  Number                             *tmp0,
                  Number                             *tmp1,
                  const int                           slot,
                  const int                           n_cells_in_batch,
                  const int                           thread_id,
                  const int                           block_size)
    {
      component_values<dim, n_t, n_q, 0, dof_to_quad>(team_member,
                                                      shape_values_normal,
                                                      shape_values_tangential,
                                                      values,
                                                      tmp0,
                                                      tmp1,
                                                      n_cells_in_batch,
                                                      thread_id,
                                                      block_size);
      component_values<dim, n_t, n_q, 1, dof_to_quad>(team_member,
                                                      shape_values_normal,
                                                      shape_values_tangential,
                                                      values + slot,
                                                      tmp0,
                                                      tmp1,
                                                      n_cells_in_batch,
                                                      thread_id,
                                                      block_size);
      if constexpr (dim == 3)
        {
          component_values<dim, n_t, n_q, 2, dof_to_quad>(team_member,
                                                          shape_values_normal,
                                                          shape_values_tangential,
                                                          values + 2 * slot,
                                                          tmp0,
                                                          tmp1,
                                                          n_cells_in_batch,
                                                          thread_id,
                                                          block_size);
        }
    }



    // compute_cell() written with the sum-factorization primitives of
    // Custom::Parallel: factor_mass (u, v) + factor_laplace (grad u, grad v)
    // on affine cells. n_t = shape_info[0].fe_degree: n_t + 1 dofs along the
    // normal direction of a component, n_t along the others.
    template <int dim, int n_t, int n_q, typename Number>
    void
    compute_cell_abstracted(const DeviceView<Number> shape_values_normal,
                            const DeviceView<Number> shape_values_tangential,
                            const DeviceView<Number> co_shape_gradients,
                            const DeviceView<Number> geometric_tensor_mass,
                            const DeviceView<Number> geometric_tensor_stiffness,
                            const DeviceView<Number> vector_in,
                            DeviceView<Number>       vector_out,
                            const DoFIndicesView     dof_indices,
                            const unsigned int       n_cells,
                            const Number             factor_mass    = Number(1),
                            const Number             factor_laplace = Number(1),
                            const unsigned int n_cells_per_batch    = numbers::invalid_unsigned_int,
                            const unsigned int n_blocks             = numbers::invalid_unsigned_int,
                            const unsigned int threads_per_block    = numbers::invalid_unsigned_int)
    {
      static_assert(dim == 2 || dim == 3, "only dim = 2, 3");
      static_assert(n_t > 1, "degree 0 not supported");
      static_assert(n_q >= n_t + 1, "scratch slots are sized for n_q^dim");

      if (n_cells == 0)
        return;

      constexpr int n_n                  = n_t + 1;
      constexpr int n_q_total            = Utilities::pow(n_q, dim);
      constexpr int n_dofs_per_component = n_n * Utilities::pow(n_t, dim - 1);
      constexpr int n_sym                = (dim * (dim + 1)) / 2;
      constexpr int n_scratch_arrays     = dim * (1 + dim); // values and gradients per component

      const int nelmt = n_cells;

      const BK3::DG::LaunchParameters launch =
        BK3::DG::launch_parameters<Number>(nelmt,
                                           n_scratch_arrays * n_q_total,
                                           Utilities::pow(n_q, dim - 1),
                                           n_cells_per_batch,
                                           n_blocks,
                                           threads_per_block);
      const int nelmtPerBatch = launch.cells_per_batch;

      const int ssize = n_n * n_q +                                   // normal shape values
                        n_t * n_q +                                   // tangential shape values
                        n_q * n_q +                                   // co-shape gradients
                        n_scratch_arrays * nelmtPerBatch * n_q_total; // values, gradients

      const int shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "rt_compute_cell_abstracted", policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values_normal     = scratch;
          Number *s_shape_values_tangential = s_shape_values_normal + n_n * n_q;
          Number *s_co_shape_gradients      = s_shape_values_tangential + n_t * n_q;
          Number *s_values                  = s_co_shape_gradients + n_q * n_q;
          Number *s_gradients               = s_values + dim * nelmtPerBatch * n_q_total;

          // component c at s_values + c * slot, gradient d of component c
          // at s_gradients + (c * dim + d) * slot
          const int slot = nelmtPerBatch * n_q_total;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < n_n * n_q; tid += blockSize)
            s_shape_values_normal[tid] = shape_values_normal[tid];

          for (int tid = threadIdx; tid < n_t * n_q; tid += blockSize)
            s_shape_values_tangential[tid] = shape_values_tangential[tid];

          for (int tid = threadIdx; tid < n_q * n_q; tid += blockSize)
            s_co_shape_gradients[tid] = co_shape_gradients[tid];
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;
               eb += team_member.league_size())
            {
              const int first_cell = eb * nelmtPerBatch;
              const int c_nelmtPerBatch =
                (first_cell + nelmtPerBatch > nelmt) ? (nelmt - first_cell) : nelmtPerBatch;

              const Custom::Parallel::
                EvaluatorTensorProduct<Custom::Parallel::evaluate_general, dim, n_q, n_q, Number>
                  eval(team_member,
                       nullptr,
                       nullptr,
                       s_co_shape_gradients,
                       nullptr,
                       c_nelmtPerBatch,
                       threadIdx,
                       blockSize);

              read_dof_values<dim, n_dofs_per_component>(team_member,
                                                         dof_indices,
                                                         vector_in,
                                                         s_values,
                                                         slot,
                                                         first_cell,
                                                         c_nelmtPerBatch,
                                                         threadIdx,
                                                         blockSize);

              // dofs -> quadrature points, the gradient slots as scratch
              vector_values<dim, n_t, n_q, true>(team_member,
                                                 s_shape_values_normal,
                                                 s_shape_values_tangential,
                                                 s_values,
                                                 s_gradients,
                                                 s_gradients + slot,
                                                 slot,
                                                 c_nelmtPerBatch,
                                                 threadIdx,
                                                 blockSize);

              // reference gradients times the stiffness metric
              for (int c = 0; c < dim; ++c)
                eval.template co_gradient_and_multiply_tensor<true>(
                  s_values + c * slot,
                  s_gradients + c * dim * slot,
                  slot,
                  geometric_tensor_stiffness.data() +
                    static_cast<std::size_t>(first_cell) * n_sym * n_q_total);

              // Piola: components coupled by the mass metric
              for (int tid = threadIdx; tid < c_nelmtPerBatch * n_q_total; tid += blockSize)
                {
                  const Number *tensor =
                    geometric_tensor_mass.data() +
                    static_cast<std::size_t>(first_cell + tid / n_q_total) * n_sym * n_q_total +
                    tid % n_q_total;

                  Number G[dim][dim];
                  for (int d1 = 0, s = 0; d1 < dim; ++d1)
                    for (int d2 = d1; d2 < dim; ++d2, ++s)
                      {
                        G[d1][d2] = tensor[s * n_q_total];
                        G[d2][d1] = G[d1][d2];
                      }

                  Number value[dim], gradient[dim][dim];
                  for (int c = 0; c < dim; ++c)
                    {
                      value[c] = factor_mass * s_values[c * slot + tid];
                      for (int d = 0; d < dim; ++d)
                        gradient[c][d] = factor_laplace * s_gradients[(c * dim + d) * slot + tid];
                    }

                  for (int c = 0; c < dim; ++c)
                    {
                      Number sum = 0;
                      for (int k = 0; k < dim; ++k)
                        sum += G[c][k] * value[k];
                      s_values[c * slot + tid] = sum;

                      for (int d = 0; d < dim; ++d)
                        {
                          Number sum_d = 0;
                          for (int k = 0; k < dim; ++k)
                            sum_d += G[c][k] * gradient[k][d];
                          s_gradients[(c * dim + d) * slot + tid] = sum_d;
                        }
                    }
                }
              team_member.team_barrier();

              // divergence, added to the values
              for (int c = 0; c < dim; ++c)
                eval.template co_gradient<true, true>(s_gradients + c * dim * slot,
                                                      s_values + c * slot,
                                                      slot);

              // quadrature points -> dofs
              vector_values<dim, n_t, n_q, false>(team_member,
                                                  s_shape_values_normal,
                                                  s_shape_values_tangential,
                                                  s_values,
                                                  s_gradients,
                                                  s_gradients + slot,
                                                  slot,
                                                  c_nelmtPerBatch,
                                                  threadIdx,
                                                  blockSize);

              distribute_dof_values<dim, n_dofs_per_component>(team_member,
                                                               dof_indices,
                                                               s_values,
                                                               slot,
                                                               vector_out,
                                                               first_cell,
                                                               c_nelmtPerBatch,
                                                               threadIdx,
                                                               blockSize);
            }
        });
      Kokkos::fence();
    }

  } // namespace RT
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
