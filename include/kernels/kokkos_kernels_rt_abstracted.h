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



    // registers per thread of the launch bound of compute_cell_abstracted():
    // lowest spill-free count, nvcc 13.0 sm_90 and sm_80, 3D, n_q = 3 to 6,
    // where shared memory does not cap the teams per SM first; 0: no bounds
    // (sm_80 double n_q = 6 spills below the 128 it uses)
    template <int dim, int n_q, typename Number>
    constexpr int
    cell_launch_registers()
    {
#ifdef KOKKOS_ARCH_AMPERE80
      constexpr int registers_double[4] = {56, 88, 72, 0};
      constexpr int registers_float[4]  = {40, 48, 64, 80};
#else
      constexpr int registers_double[4] = {64, 64, 72, 88};
      constexpr int registers_float[4]  = {48, 48, 64, 64};
#endif
      if (dim != 3 || n_q < 3 || n_q > 6)
        return 0;
      return sizeof(Number) == 8 ? registers_double[n_q - 3] : registers_float[n_q - 3];
    }



    // compute_cell() written with the sum-factorization primitives of
    // Custom::Parallel: factor_mass (u, v) + factor_laplace (grad u, grad v)
    // on affine cells. n_t = shape_info[0].fe_degree: n_t + 1 dofs along the
    // normal direction of a component, n_t along the others.
    // interpolate_to_faces: also writes the reference values and normal
    // derivatives at the face points, component c of cell `cell` at
    // (m, face, c * n_cells + cell).
    template <int dim, int n_t, int n_q, typename Number>
    void
    compute_cell_abstracted(
      const DeviceView<Number> shape_values_normal,
      const DeviceView<Number> shape_values_tangential,
      const DeviceView<Number> co_shape_gradients,
      const DeviceView<Number> geometric_tensor_mass,
      const DeviceView<Number> geometric_tensor_stiffness,
      const DeviceView<Number> jacobian,
      const DeviceView<Number> jacobian_inverse_transpose,
      const DeviceView<Number> gradient_jacobian,
      const DeviceView <Number> cell_inverse_jacobian_determinant,
      const DeviceView <Number> quadrature_weights,
      const DeviceView<Number> vector_in,
      const DeviceView<Number> speed_in,
      DeviceView<Number>       vector_out,
      const DoFIndicesView     dof_indices,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                         interpolate_quad_to_boundary,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_values_at_quads,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                         face_speed_values_at_quads,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                         face_normal_derivatives_at_quads,
      const bool         interpolate_to_faces,
      const unsigned int n_cells,
      const Number       factor_mass       = Number(1),
      const Number       factor_laplace    = Number(1),
      const unsigned int n_cells_per_batch = numbers::invalid_unsigned_int,
      const unsigned int n_blocks          = numbers::invalid_unsigned_int,
      const unsigned int threads_per_block = numbers::invalid_unsigned_int)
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
      constexpr int n_scratch_arrays     = dim * (2 + dim); // values, speed values and gradients per component

      const int nelmt = n_cells;

      const BK3::DG::LaunchParameters launch =
        BK3::DG::launch_parameters<Number>(nelmt,
                                           n_scratch_arrays * n_q_total,
                                           Utilities::pow(n_q, dim - 1),
                                           n_cells_per_batch,
                                           n_blocks,
                                           threads_per_block);
      const int nelmtPerBatch = launch.cells_per_batch;

      const int ssize = n_n * n_q + // normal shape values
                        n_t * n_q + // tangential shape values
                        n_q * n_q + // co-shape gradients
                        4 * n_q +   // interpolate quad to boundary
                        n_scratch_arrays * nelmtPerBatch * n_q_total; // values, speed values and gradients

      const int shmem_size = ssize * sizeof(Number);

      constexpr int registers = cell_launch_registers<dim, n_q, Number>();
      using Bounds            = BK3::DG::BatchedLaunchBounds<Number,
                                                  n_scratch_arrays * n_q_total,
                                                  Utilities::pow(n_q, dim - 1),
                                                  registers>;
      AssertThrow(registers == 0 || launch.threads_per_block <= Bounds::max_threads,
                  ExcMessage("team size above the launch bound"));

      using Policy      = Kokkos::TeamPolicy<typename Bounds::type>;
      using member_type = typename Policy::member_type;
      Policy policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "rt_compute_cell_abstracted", policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values_normal     = scratch;
          Number *s_shape_values_tangential = s_shape_values_normal + n_n * n_q;
          Number *s_co_shape_gradients      = s_shape_values_tangential + n_t * n_q;
          Number *s_quad_to_boundary        = s_co_shape_gradients + n_q * n_q;
          Number *s_values                  = s_quad_to_boundary + 4 * n_q;
          Number *s_speeds                  = s_values + dim * nelmtPerBatch * n_q_total;
          Number *s_gradients               = s_speeds + dim * nelmtPerBatch * n_q_total;          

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

          if (interpolate_to_faces)
            for (int tid = threadIdx; tid < n_q; tid += blockSize)
              {
                s_quad_to_boundary[0 * n_q + tid] = interpolate_quad_to_boundary(0, tid, 0);
                s_quad_to_boundary[1 * n_q + tid] = interpolate_quad_to_boundary(0, tid, 1);
                s_quad_to_boundary[2 * n_q + tid] = interpolate_quad_to_boundary(1, tid, 0);
                s_quad_to_boundary[3 * n_q + tid] = interpolate_quad_to_boundary(1, tid, 1);
              }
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
              read_dof_values<dim, n_dofs_per_component>(team_member,
                                                         dof_indices,
                                                         speed_in,
                                                         s_speeds,
                                                         slot,
                                                         first_cell,
                                                         c_nelmtPerBatch,
                                                         threadIdx,
                                                         blockSize);

              // dofs -> quadrature points (for the value field), the gradient slots as scratch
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
              // dofs -> quadrature points (for the convective speed), the gradient slots as scratch
              vector_values<dim, n_t, n_q, true>(team_member,
                                                 s_shape_values_normal,
                                                 s_shape_values_tangential,
                                                 s_speeds,
                                                 s_gradients,
                                                 s_gradients + slot,
                                                 slot,
                                                 c_nelmtPerBatch,
                                                 threadIdx,
                                                 blockSize);

              if (interpolate_to_faces)
                for (int c = 0; c < dim; ++c)
                {
                  BK3::DG::interpolate_faces<dim, n_q, false>(team_member,
                                                              s_quad_to_boundary,
                                                              s_values + c * slot,
                                                              face_values_at_quads,
                                                              face_normal_derivatives_at_quads,
                                                              std::size_t(c) * n_cells + first_cell,
                                                              c_nelmtPerBatch,
                                                              threadIdx,
                                                              blockSize);
                  BK3::DG::interpolate_values_to_faces<dim, n_q, false>(team_member,
                                                                  s_quad_to_boundary,
                                                                  s_speeds + c * slot,
                                                                  face_speed_values_at_quads,
                                                                  std::size_t(c) * n_cells + first_cell,
                                                                  c_nelmtPerBatch,
                                                                  threadIdx,
                                                                  blockSize);
                }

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

                  const Number *tensor_stiffness =
                    geometric_tensor_stiffness.data() +
                    static_cast<std::size_t>(first_cell + tid / n_q_total) * n_sym * n_q_total +
                    tid % n_q_total;
                  
                  const Number inverse_jacobian_determinant =
                        cell_inverse_jacobian_determinant[static_cast<std::size_t>(first_cell + tid / n_q_total) 
                                                  * n_q_total + tid % n_q_total];
                  const Number quad_weight =
                        quadrature_weights[static_cast<std::size_t>(first_cell + tid / n_q_total) 
                                                  * n_q_total + tid % n_q_total];
                  const Number *tensor_gradient_jacobian = gradient_jacobian.data() + 
                    static_cast<std::size_t>(first_cell + tid / n_q_total) * dim * n_sym * n_q_total +
                    tid % n_q_total;
                  
                  const Number *tensor_jacobian_inverse_transpose =
                    jacobian_inverse_transpose.data() + 
                    static_cast<std::size_t>(first_cell + tid / n_q_total) * dim * dim * n_q_total +
                    tid % n_q_total;
                  const Number *tensor_jacobian = 
                    jacobian.data() + 
                    static_cast<std::size_t>(first_cell + tid / n_q_total) * dim * dim * n_q_total +
                    tid % n_q_total; 

                  //Unwrapping necessary Jacobians and related tensors
                  Number G[dim][dim], J[dim][dim], J_inv_transpose[dim][dim],
                      gradJ[dim][dim][dim], J_inv_transpose_gradJ[dim], G_stiff[dim][dim];
                  for (int d1 = 0, s = 0; d1 < dim; ++d1)
                    for (int d2 = d1; d2 < dim; ++d2, ++s)
                      {
                        G[d1][d2] = tensor[s * n_q_total];
                        G[d2][d1] = G[d1][d2];

                        G_stiff[d1][d2] = tensor_stiffness[s * n_q_total];
                        G_stiff[d2][d1] = G_stiff[d1][d2];
                      }
                  for (int d1 = 0; d1 < dim; ++d1)
                    for (int d2 = 0; d2 < dim; ++d2)
                    {
                      J[d1][d2] = tensor_jacobian[(d1 * dim + d2) * n_q_total];
                      J_inv_transpose[d1][d2] = tensor_jacobian_inverse_transpose[(d1 * dim +d2) * n_q_total];
                    }
                  for (int c = 0, s = 0; c < dim; ++c)
                    for (int d1 = 0; d1 < dim; ++d1)
                      for (int d2 = d1; d2 < dim; ++d2, ++s)
                      {
                        gradJ[c][d1][d2] = tensor_gradient_jacobian[s * n_q_total];
                        gradJ[c][d2][d1] = gradJ[c][d1][d2];
                      }
                  for (int c = 0; c < dim; ++c)
                    {
                      J_inv_transpose_gradJ[c] = 0;
                      for (int d1 = 0; d1 < dim; ++d1)
                        for (int d2 = 0; d2 < dim; ++d2)
                          J_inv_transpose_gradJ[c] += J_inv_transpose[d1][d2] * gradJ[d1][d2][c];
                    }
                  Number value[dim], gradient[dim][dim], speed[dim], outer_product[dim][dim],
                      gradient_temp[dim][dim];
                  Number value_temp[dim], geometric_tensor_2Dtemp[dim][dim], geometric_tensor_temp[dim],
                      gradJtU[dim][dim], JtU[dim];
                  for (int c = 0; c < dim; ++c)
                    {
                      value[c] = s_values[c * slot + tid];
                      speed[c] = s_speeds[c * slot + tid];
                      geometric_tensor_temp[c] = 0;
                      value_temp[c] = value[c];
                      JtU[c] = 0;
                      for (int d = 0; d < dim; ++d)
                      {
                        gradient[c][d] = factor_laplace * s_gradients[(c * dim + d) * slot + tid];
                        //value[c] -= gradient[c][d] * J_inv_transpose_gradJ[d];
                        gradient_temp[c][d] = 0;
                        geometric_tensor_2Dtemp[c][d] = 0;
                        gradJtU[c][d] = 0;
                      }
                    }
                  
                  for (int c = 0; c < dim; ++c)
                    for (int d = 0; d < dim; ++d)
                    {
                      geometric_tensor_temp[c] += J_inv_transpose_gradJ[d] *
                        G_stiff[d][c]; 
                      
                      JtU[c] += J[c][d] * value_temp[d];
                      for (int k = 0; k < dim; ++k)
                      {
                        gradient_temp[c][d] += gradient[k][d] * J[c][k];
                        gradJtU[c][d] += gradJ[c][k][d] * value_temp[k];
                      }
                    }
                  for (int c = 0; c < dim; ++c)
                    for (int d = 0; d < dim; ++d)
                    {

                      for (int k = 0; k < dim; ++k)
                      {
                        geometric_tensor_2Dtemp[c][d] += 
                          gradJtU[c][k] * G_stiff[k][d];
                      }
                    } 
                  for (int c = 0; c < dim; ++c)
                    {
                      Number sum = 0, sum_c = 0;
                      for (int k = 0; k < dim; ++k)
                      {
                        sum += G[c][k] * factor_mass * value[k];
                        sum_c += G[k][c] * value[k];
                      }
                      s_values[c * slot + tid] = sum;

                      for (int d = 0; d < dim; ++d)
                        {
                          Number sum_d = 0;
                          for (int k = 0; k < dim; ++k)
                          {
                            sum_d += G[c][k] * gradient[k][d];
                            sum_d -= factor_laplace * geometric_tensor_temp[d] * G[c][k] 
                              * value_temp[k];
                            sum_d += factor_laplace * J[k][c] * geometric_tensor_2Dtemp[k][d] * 
                              inverse_jacobian_determinant * quad_weight; 
                            //Adding terms coming from the Laplace operator with general mesh
                            s_values[c * slot + tid] -= G[c][k] * gradient[k][d] *
                              J_inv_transpose_gradJ[d]; 
                            s_values[c * slot + tid] += gradient_temp[d][k] * gradJ[d][c][k] * 
                              inverse_jacobian_determinant * quad_weight;
                            s_values[c * slot + tid] += factor_laplace * geometric_tensor_2Dtemp[d][k] * 
                              (-J_inv_transpose_gradJ[k] * J[d][c] + gradJ[d][c][k]) * 
                              inverse_jacobian_determinant * quad_weight;
                            s_values[c * slot + tid] += factor_laplace * G[k][c] * value_temp[k] * 
                              geometric_tensor_temp[d] * J_inv_transpose_gradJ[d];
                            s_values[c * slot + tid] -= factor_laplace * gradJ[k][c][d] * JtU[k] *
                              geometric_tensor_temp[d] * inverse_jacobian_determinant * quad_weight;
                            
                            //Adding terms coming from convective operator with general mesh
                            s_values[c * slot + tid] -= JtU[d] * speed[k] * gradJ[d][c][k] *
                              inverse_jacobian_determinant * inverse_jacobian_determinant * quad_weight;
                            s_values[c * slot + tid] += G[d][c] * J_inv_transpose_gradJ[k] *
                              value_temp[d] * speed[k] * inverse_jacobian_determinant;
                            
                          }
                          s_gradients[(c * dim + d) * slot + tid] = sum_d;
                          outer_product[c][d] = 
                                -sum_c * speed[d] * inverse_jacobian_determinant;
                          s_gradients[(c * dim + d) * slot + tid] += outer_product[c][d];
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

    // SIPG face terms of factor_laplace (grad u, grad v), inner faces
    // (n_sides = 2) and boundary faces (n_sides = 1; boundary id 0 natural,
    // others homogeneous Dirichlet), written with
    // Custom::Parallel::EvaluatorTensorProduct in dim - 1 dimensions:
    // (side s, component c) of face e is element (s * dim + c) * n_faces + e.
    // Reads the reference values and normal derivatives compute_cell_abstracted()
    // wrote at the face points, maps them with the Piola matrix of the cell,
    // overwrites them with the reference test contributions.
    template <int dim, int n_q, typename Number, int n_sides, typename GeometryView, typename FaceView>
    void
    compute_faces_abstracted(
      const char                                                      *label,
      const DeviceView<Number>                                         co_shape_gradients,
      const GeometryView                                               piola_face,
      const GeometryView                                               det_J_inv,
      const GeometryView                                               jacobians_times_normal,
      const GeometryView                                               jxw_values,
      const GeometryView                                               gradJ,
      const GeometryView                                               J_inv_T,
      const FaceView                                                   normals,
      const Kokkos::View<Number *, MemorySpace::Default::kokkos_space> penalty_parameters,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>     face_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>     face_speeds_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads,
      const Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space> face_info,
      const unsigned int                                                        n_faces,
      const unsigned int                                                        n_cells,
      const Number                                                              factor_laplace,
      const Number                                                              factor_LF,
      const unsigned int                                                        n_faces_per_batch,
      const unsigned int                                                        n_blocks,
      const unsigned int                                                        threads_per_block)
    {
      static_assert(dim == 2 || dim == 3, "only dim = 2, 3");
      static_assert(n_sides == 1 || n_sides == 2, "inner (2) or boundary (1) faces");

      if (n_faces == 0)
        return;

      constexpr int n_q_face = Utilities::pow(n_q, dim - 1);
      // per side and component: values and the dim - 1 tangential derivatives
      constexpr int n_scratch_arrays = n_sides * dim * dim;

      const int nelmt = n_faces;
      constexpr int n_sym                = (dim * (dim + 1)) / 2;

      const BK3::DG::LaunchParameters launch =
        BK3::DG::launch_parameters<Number>(nelmt,
                                           n_scratch_arrays * n_q_face,
                                           Utilities::pow(n_q, dim - 2),
                                           n_faces_per_batch,
                                           n_blocks,
                                           threads_per_block);
      const int nelmtPerBatch = launch.cells_per_batch;

      const int ssize = n_q * n_q +                                  // co-shape gradients
                        n_scratch_arrays * nelmtPerBatch * n_q_face; // values, derivatives

      const int shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        label, policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_co_shape_gradients = scratch;
          Number *s_values             = s_co_shape_gradients + n_q * n_q;
          Number *s_tangential         = s_values + n_sides * dim * nelmtPerBatch * n_q_face;

          const int component_stride = n_sides * dim * nelmtPerBatch * n_q_face;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < n_q * n_q; tid += blockSize)
            s_co_shape_gradients[tid] = co_shape_gradients[tid];
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;
               eb += team_member.league_size())
            {
              const int first_face = eb * nelmtPerBatch;
              const int c_nelmtPerBatch =
                (first_face + nelmtPerBatch > nelmt) ? (nelmt - first_face) : nelmtPerBatch;

              // (side s, component c) at (s * dim + c) * block
              const int block = c_nelmtPerBatch * n_q_face;

              const Custom::Parallel::EvaluatorTensorProduct<Custom::Parallel::evaluate_general,
                                                             dim - 1,
                                                             n_q,
                                                             n_q,
                                                             Number>
                eval(team_member,
                     nullptr,
                     nullptr,
                     s_co_shape_gradients,
                     nullptr,
                     n_sides * dim * c_nelmtPerBatch,
                     threadIdx,
                     blockSize);

              for (int tid = threadIdx; tid < block; tid += blockSize)
                {
                  const int f = first_face + tid / n_q_face;
                  const int m = tid % n_q_face;

                  for (int s = 0; s < n_sides; ++s)
                    for (int c = 0; c < dim; ++c)
                      s_values[(s * dim + c) * block + tid] =
                        face_values_at_quads(m,
                                             face_info(f, 2 + s),
                                             std::size_t(c) * n_cells + face_info(f, s));
                }
              team_member.team_barrier();

              // tangential derivatives
              eval.template co_gradient<false, false>(s_values, s_tangential, component_stride);

              // physical normal derivatives, SIPG flux, test contributions
              for (int tid = threadIdx; tid < block; tid += blockSize)
                {
                  const int f = first_face + tid / n_q_face;
                  const int m = tid % n_q_face;

                  const int normal_direction = face_info(f, 2) / 2;

                  Number u[n_sides][dim], w[n_sides][dim], normal_derivative[n_sides][dim], piola[n_sides][dim][dim],
                    jac_per_n[n_sides][dim], jxw[n_sides], normal[n_sides][dim], lambdas[n_sides], uxwxn[n_sides][dim],
                    gradj[n_sides][dim][dim][dim], inv_transp_j[n_sides][dim][dim], det_inv[n_sides], J_invTxgradJxJInvn[n_sides];

                  for (int s = 0; s < n_sides; ++s)
                    {
                      const std::size_t cell = face_info(f, s);

                      jxw[s] = BK3::DG::side_entry(jxw_values, std::size_t(f) * n_q_face + m, s);
                      det_inv[s] = BK3::DG::side_entry(det_J_inv, std::size_t(f) * n_q_face + m, s);
                      for (int d = 0; d < dim; ++d)
                        {
                          jac_per_n[s][d] =
                            BK3::DG::side_entry(jacobians_times_normal,
                                                (std::size_t(f) * dim + d) * n_q_face + m,
                                                s);
                          normal[s][d] = 
                            BK3::DG::side_entry(normals, 
                                                (std::size_t(f) * dim + d) * n_q_face + m, s);
                        }
                      int index = 0;
                      for (int i = 0; i < dim; ++i)
                        for (int j = 0; j < dim; ++j)
                        {
                          piola[s][i][j] = BK3::DG::side_entry(piola_face, ((std::size_t(f) * dim + i) * dim + j) * n_q_face + m, s);
                          inv_transp_j[s][i][j] = BK3::DG::side_entry(J_inv_T, 
                            ((std::size_t(f) * dim + i) * dim + j) * n_q_face + m, s);
                          for (int k = j; k < dim; ++k)
                            {
                              const Number v = BK3::DG::side_entry(gradJ, (std::size_t(f) * dim * n_sym + index) * n_q_face + m, s);
                              gradj[s][i][j][k] = v;
                              gradj[s][i][k][j] = v;
                              ++index;
                            }
                        }
                      Number u_ref[dim], w_ref[dim], normal_derivative_ref[dim], J_inv_TxgradJ[dim], gradJxU[dim][dim];
                      for (int c = 0; c < dim; ++c)
                        {
                          Number sum = 0; 
                          const int i = (s * dim + c) * block + tid;

                          u_ref[c] = s_values[i];
                          w_ref[c] = face_speeds_values_at_quads(m,
                                             face_info(f, 2 + s),
                                             std::size_t(c) * n_cells + face_info(f, s));

                          // tangential direction t of the face is reference
                          // direction t + (t >= normal_direction)
                          normal_derivative_ref[c] =
                            face_normal_derivatives_at_quads(m,
                                                             face_info(f, 2 + s),
                                                             std::size_t(c) * n_cells + cell) *
                            jac_per_n[s][normal_direction];
                          for (int t = 0; t < dim - 1; ++t)
                            normal_derivative_ref[c] += s_tangential[t * component_stride + i] *
                                                        jac_per_n[s][t + (t >= normal_direction)];
                          for (int d = 0; d < dim; ++d)
                          {
                            gradJxU[c][d] = 0;
                            for (int k = 0; k<dim; ++k)
                            {
                              sum += inv_transp_j[s][d][k] * gradj[s][d][k][c];
                            }
                          }
                          J_inv_TxgradJ[c] = sum;
                        }
                      lambdas[s] = 0;
                      J_invTxgradJxJInvn[s] = 0;
                      for (int c = 0; c < dim; ++c)
                        {
                          J_invTxgradJxJInvn[s] += J_inv_TxgradJ[c] * jac_per_n[s][c];
                          u[s][c]                 = 0;
                          w[s][c]                 = 0;
                          normal_derivative[s][c] = 0;
                          for (int k = 0; k < dim; ++k)
                            {
                              u[s][c] += piola[s][c][k] * u_ref[k];
                              w[s][c] += piola[s][c][k] * w_ref[k];
                              normal_derivative[s][c] += piola[s][c][k] * normal_derivative_ref[k];
                              for (int d = 0; d<dim; ++d)
                              {
                                gradJxU[c][k] += gradj[s][c][d][k] * u_ref[d];
                              }
                            }
                            lambdas[s] += w[s][c] * normal[s][c];
                        }
                      
                      for (int c = 0; c < dim; ++c)
                        {
                          uxwxn[s][c]              = 0;
                          for (int k = 0; k < dim; ++k)
                            {
                              uxwxn[s][c] += u[s][c] * w[s][k] * normal[s][k];
                              normal_derivative[s][c] += gradJxU[c][k] * jac_per_n[s][k]  * det_inv[s];
                              normal_derivative[s][c] -= J_inv_TxgradJ[k] * jac_per_n[s][k] * u[s][c];
                            }
                          }
                      lambdas[s] = Kokkos::abs(lambdas[s]);
                    }

                  // physical test contributions, without JxW
                  Number value_test[dim], normal_test[dim];
                  {
                    bool dirichlet = true;
                    if constexpr (n_sides == 1)
                      {
                        dirichlet = face_info(f, 3) != 0;
                      }
                    const Number sigma = penalty_parameters(f);

                    const Number factor_LF_ = factor_LF;
                    for (int c = 0; c < dim; ++c)
                      {
                        Number solution_jump, average_normal_derivative, 
                          average_outer_product_normal, lambda;
                        if constexpr (n_sides == 2)
                          {
                            solution_jump = u[0][c] - u[1][c];
                            lambda = Number(0.5) * Kokkos::max(lambdas[0], lambdas[1]) * factor_LF_;
                            average_normal_derivative =
                              Number(0.5) * (normal_derivative[0][c] + normal_derivative[1][c]);
                            average_outer_product_normal =
                              Number(0.5) * (uxwxn[0][c] + uxwxn[1][c]);
                          }
                        else
                          {
                            solution_jump = dirichlet ? Number(2) * u[0][c] : Number(0);
                            lambda = Number(0.5) * lambdas[0] * factor_LF_;
                            average_normal_derivative =
                              dirichlet ? normal_derivative[0][c] : Number(0);
                            average_outer_product_normal = dirichlet ? Number(0) : uxwxn[0][c];
                          }                        

                        value_test[c] =
                          factor_laplace * (solution_jump * sigma - average_normal_derivative)
                          + average_outer_product_normal + lambda * solution_jump;
                        normal_test[c] = -factor_laplace * Number(0.5) * solution_jump;
                      }

                  }

                  // to the reference test functions: transposed Piola, JxW
                  for (int s = 0; s < n_sides; ++s)
                    {
                      const std::size_t cell = face_info(f, s);

                      for (int c = 0; c < dim; ++c)
                        {
                          Number value_ref = 0, normal_ref = 0;

                          for (int k = 0; k < dim; ++k)
                            {
                              value_ref += piola[s][k][c] * value_test[k];
                              normal_ref += piola[s][k][c] * normal_test[k];
                            }
                          value_ref *= (s == 0 ? 1 : -1) * jxw[s];
                          normal_ref *= jxw[s];
                          
                          Number sum  = 0;
                          for (int d = 0; d <  dim; ++d)
                            {
                              for (int k = 0; k < dim; ++k)
                                {
                                  sum += normal_test[k] * gradj[s][k][c][d] * jac_per_n[s][d] * det_inv[s];
                                }
                              sum -= normal_test[d] * J_invTxgradJxJInvn[s] * piola[s][d][c];
                            }
                          value_ref  += sum * jxw[s];
                          const int i = (s * dim + c) * block + tid;

                          s_values[i] = value_ref;
                          for (int t = 0; t < dim - 1; ++t)
                            s_tangential[t * component_stride + i] =
                              normal_ref * jac_per_n[s][t + (t >= normal_direction)];

                          face_normal_derivatives_at_quads(m,
                                                           face_info(f, 2 + s),
                                                           std::size_t(c) * n_cells + cell) =
                            normal_ref * jac_per_n[s][normal_direction];
                        }
                    }
                }
              team_member.team_barrier();

              // values += transposed tangential derivatives
              eval.template co_gradient<true, true>(s_tangential, s_values, component_stride);

              for (int tid = threadIdx; tid < block; tid += blockSize)
                {
                  const int f = first_face + tid / n_q_face;
                  const int m = tid % n_q_face;

                  for (int s = 0; s < n_sides; ++s)
                    for (int c = 0; c < dim; ++c)
                      face_values_at_quads(m,
                                           face_info(f, 2 + s),
                                           std::size_t(c) * n_cells + face_info(f, s)) =
                        s_values[(s * dim + c) * block + tid];
                }
              team_member.team_barrier();
            }
        });
      Kokkos::fence();
    }



    // The face contributions at the face points go to the cell quadrature
    // points (interpolate_faces<transpose>), then to the dofs, and are added
    // to vector_out.
    template <int dim, int n_t, int n_q, typename Number>
    void
    distribute_face_to_global_abstracted(
      const DeviceView<Number> shape_values_normal,
      const DeviceView<Number> shape_values_tangential,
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
      static_assert(n_q >= n_t + 1, "scratch slots are sized for n_q^dim");

      if (n_cells == 0)
        return;

      constexpr int n_n                  = n_t + 1;
      constexpr int n_q_total            = Utilities::pow(n_q, dim);
      constexpr int n_dofs_per_component = n_n * Utilities::pow(n_t, dim - 1);
      constexpr int n_scratch_arrays     = dim + 2; // values per component, 2 temporaries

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
                        4 * n_q +                                     // quad to boundary
                        n_scratch_arrays * nelmtPerBatch * n_q_total; // values, temporaries

      const int shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "rt_distribute_face_to_global_abstracted", policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values_normal     = scratch;
          Number *s_shape_values_tangential = s_shape_values_normal + n_n * n_q;
          Number *s_quad_to_boundary        = s_shape_values_tangential + n_t * n_q;
          Number *s_values                  = s_quad_to_boundary + 4 * n_q;

          const int slot = nelmtPerBatch * n_q_total;
          Number   *t0   = s_values + dim * slot;
          Number   *t1   = s_values + (dim + 1) * slot;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < n_n * n_q; tid += blockSize)
            s_shape_values_normal[tid] = shape_values_normal[tid];

          for (int tid = threadIdx; tid < n_t * n_q; tid += blockSize)
            s_shape_values_tangential[tid] = shape_values_tangential[tid];

          for (int tid = threadIdx; tid < n_q; tid += blockSize)
            {
              s_quad_to_boundary[0 * n_q + tid] = interpolate_quad_to_boundary(0, tid, 0);
              s_quad_to_boundary[1 * n_q + tid] = interpolate_quad_to_boundary(0, tid, 1);
              s_quad_to_boundary[2 * n_q + tid] = interpolate_quad_to_boundary(1, tid, 0);
              s_quad_to_boundary[3 * n_q + tid] = interpolate_quad_to_boundary(1, tid, 1);
            }
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;
               eb += team_member.league_size())
            {
              const int first_cell = eb * nelmtPerBatch;
              const int c_nelmtPerBatch =
                (first_cell + nelmtPerBatch > nelmt) ? (nelmt - first_cell) : nelmtPerBatch;

              for (int c = 0; c < dim; ++c)
                BK3::DG::interpolate_faces<dim, n_q, true>(team_member,
                                                           s_quad_to_boundary,
                                                           s_values + c * slot,
                                                           face_values_at_quads,
                                                           face_normal_derivatives_at_quads,
                                                           std::size_t(c) * n_cells + first_cell,
                                                           c_nelmtPerBatch,
                                                           threadIdx,
                                                           blockSize);

              // quadrature points -> dofs
              vector_values<dim, n_t, n_q, false>(team_member,
                                                  s_shape_values_normal,
                                                  s_shape_values_tangential,
                                                  s_values,
                                                  t0,
                                                  t1,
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

    // compute_cell() written with the sum-factorization primitives of
    // Custom::Parallel: factor_mass (u, v) + factor_laplace (grad u, grad v)
    // on affine cells. n_t = shape_info[0].fe_degree: n_t + 1 dofs along the
    // normal direction of a component, n_t along the others.
    // interpolate_to_faces: also writes the reference values and normal
    // derivatives at the face points, component c of cell `cell` at
    // (m, face, c * n_cells + cell).
    /*template <int dim, int n_t, int n_q, typename Number>
    void
    compute_convective_cell_abstracted(
      const DeviceView<Number> shape_values_normal,
      const DeviceView<Number> shape_values_tangential,
      const DeviceView<Number> co_shape_gradients,
      const DeviceView<Number> geometric_tensor_mass,
      const DeviceView <Number> cell_inverse_jacobian_determinant,
      const DeviceView<Number> vector_in,
      const DeviceView<Number> speed_in,
      DeviceView<Number>       vector_out,
      const DoFIndicesView     dof_indices,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
        interpolate_quad_to_boundary,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_values_at_quads,
      const Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>
                         face_speed_values_at_quads,
      const bool         interpolate_to_faces,
      const unsigned int n_cells,
      const unsigned int n_cells_per_batch = numbers::invalid_unsigned_int,
      const unsigned int n_blocks          = numbers::invalid_unsigned_int,
      const unsigned int threads_per_block = numbers::invalid_unsigned_int)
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
      constexpr int n_scratch_arrays     = dim * (1 + dim); // values and speeds per component

      const int nelmt = n_cells;

      const BK3::DG::LaunchParameters launch =
        BK3::DG::launch_parameters<Number>(nelmt,
                                           n_scratch_arrays * n_q_total,
                                           Utilities::pow(n_q, dim - 1),
                                           n_cells_per_batch,
                                           n_blocks,
                                           threads_per_block);
      const int nelmtPerBatch = launch.cells_per_batch;

      const int ssize = n_n * n_q + // normal shape values
                        n_t * n_q + // tangential shape values
                        n_q * n_q + // co-shape gradients
                        4 * n_q +   // interpolate quad to boundary
                        n_scratch_arrays * nelmtPerBatch * n_q_total; // values, speeds

      const int shmem_size = ssize * sizeof(Number);

      constexpr int registers = cell_launch_registers<dim, n_q, Number>();
      using Bounds            = BK3::DG::BatchedLaunchBounds<Number,
                                                  n_scratch_arrays * n_q_total,
                                                  Utilities::pow(n_q, dim - 1),
                                                  registers>;
      AssertThrow(registers == 0 || launch.threads_per_block <= Bounds::max_threads,
                  ExcMessage("team size above the launch bound"));

      using Policy      = Kokkos::TeamPolicy<typename Bounds::type>;
      using member_type = typename Policy::member_type;
      Policy policy(launch.n_blocks, launch.threads_per_block);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        "rt_compute_cell_abstracted", policy, KOKKOS_LAMBDA(member_type team_member) {
          Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_shape_values_normal     = scratch;
          Number *s_shape_values_tangential = s_shape_values_normal + n_n * n_q;
          Number *s_co_shape_gradients      = s_shape_values_tangential + n_t * n_q;
          Number *s_quad_to_boundary        = s_co_shape_gradients + n_q * n_q;
          Number *s_speed_to_boudnary       = s_quad_to_boundary + 2 * n_q;
          Number *s_values                  = s_speed_to_boudnary + 2 * n_q;
          Number *s_speeds                  = s_values + dim * nelmtPerBatch * n_q_total;
          Number *s_outer_products          = s_speeds + dim * nelmtPerBatch * n_q_total;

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

          if (interpolate_to_faces)
            for (int tid = threadIdx; tid < n_q; tid += blockSize)
              {
                s_quad_to_boundary[0 * n_q + tid] = interpolate_quad_to_boundary(0, tid, 0);
                s_quad_to_boundary[1 * n_q + tid] = interpolate_quad_to_boundary(0, tid, 1);
                s_speed_to_boudnary[0 * n_q + tid] = interpolate_quad_to_boundary(1, tid, 0);
                s_speed_to_boudnary[1 * n_q + tid] = interpolate_quad_to_boundary(1, tid, 1);
              }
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

              read_dof_values<dim, n_dofs_per_component>(team_member,
                                                         dof_indices,
                                                         speed_in,
                                                         s_speeds,
                                                         slot,
                                                         first_cell,
                                                         c_nelmtPerBatch,
                                                         threadIdx,
                                                         blockSize);
                                                         
              // dofs -> quadrature points, the outer product slots as scratch
              vector_values<dim, n_t, n_q, true>(team_member,
                                                 s_shape_values_normal,
                                                 s_shape_values_tangential,
                                                 s_values,
                                                 s_outer_products,
                                                 s_outer_products + slot,
                                                 slot,
                                                 c_nelmtPerBatch,
                                                 threadIdx,
                                                 blockSize);

              vector_values<dim, n_t, n_q, true>(team_member,
                                                 s_shape_values_normal,
                                                 s_shape_values_tangential,
                                                 s_speeds,
                                                 s_outer_products,
                                                 s_outer_products + slot,
                                                 slot,
                                                 c_nelmtPerBatch,
                                                 threadIdx,
                                                 blockSize);


              if (interpolate_to_faces)
                for (int c = 0; c < dim; ++c)
                  {
                    BK3::DG::interpolate_values_to_faces<dim, n_q, false>(team_member,
                                                              s_quad_to_boundary,
                                                              s_values + c * slot,
                                                              face_values_at_quads,
                                                              std::size_t(c) * n_cells + first_cell,
                                                              c_nelmtPerBatch,
                                                              threadIdx,
                                                              blockSize);
                    BK3::DG::interpolate_values_to_faces<dim, n_q, false>(team_member,
                                                              s_speed_to_boundary,
                                                              s_speeds + c * slot,
                                                              face_speed_values_at_quads,
                                                              std::size_t(c) * n_cells + first_cell,
                                                              c_nelmtPerBatch,
                                                              threadIdx,
                                                              blockSize);
                  }


              // Piola: components coupled by the mass metric
              for (int tid = threadIdx; tid < c_nelmtPerBatch * n_q_total; tid += blockSize)
                {
                  const Number *tensor =
                    geometric_tensor_mass.data() +
                    static_cast<std::size_t>(first_cell + tid / n_q_total) * n_sym * n_q_total +
                    tid % n_q_total;
                  const Number inverse_jacobian_determinant =
                    cell_inverse_jacobian_determinant[first_cell + tid / n_q_total];

                  Number G[dim][dim];
                  for (int d1 = 0, s = 0; d1 < dim; ++d1)
                    for (int d2 = d1; d2 < dim; ++d2, ++s)
                      {
                        G[d1][d2] = tensor[s * n_q_total];
                        G[d2][d1] = G[d1][d2];
                      }

                  Number value[dim], speeds[dim];
                  for (int c = 0; c < dim; ++c)
                    {
                      value[c] = factor_mass * s_values[c * slot + tid];
                      speeds[c] = s_speeds[c * slot + tid];
                    }

                  for (int c1 = 0; c1 < dim; ++c1)
                    {
                      Number sum = 0;
                      for (int k = 0; k < dim; ++k)
                        sum += G[k][c1] * value[k];
                      for (unsigned int c2 = 0; c2 < dim; ++c2)
                        {
                          s_outer_products[(c1 * dim + c2) * slot + tid] = -sum * speeds[c2] * inverse_jacobian_determinant;
                        }
                    }
                }
              team_member.team_barrier();

              // divergence of outer_product written into values position
              for (int c = 0; c < dim; ++c)
                eval.template co_gradient<true, false>(s_outer_products + c * dim * slot,
                                                      s_values + c * slot,
                                                      slot);

              // quadrature points -> dofs
              vector_values<dim, n_t, n_q, false>(team_member,
                                                  s_shape_values_normal,
                                                  s_shape_values_tangential,
                                                  s_values,
                                                  s_outer_products,
                                                  s_outer_products + slot,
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
    }*/
  
      // SIPG face terms of factor_laplace (grad u, grad v), inner faces
    // (n_sides = 2) and boundary faces (n_sides = 1; boundary id 0 natural,
    // others homogeneous Dirichlet), written with
    // Custom::Parallel::EvaluatorTensorProduct in dim - 1 dimensions:
    // (side s, component c) of face e is element (s * dim + c) * n_faces + e.
    // Reads the reference values and normal derivatives compute_cell_abstracted()
    // wrote at the face points, maps them with the Piola matrix of the cell,
    // overwrites them with the reference test contributions.
    /*template <int dim, int n_q, typename Number, int n_sides, typename GeometryView>
    void
    compute_convective_faces_abstracted(
      const char                                                      *label,
      const DeviceView<Number>                                         cell_piola,
      const GeometryView                                               normal,
      const GeometryView                                               jxw_values,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>     face_values_at_quads,
      Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>     face_speeds_values_at_quads,
      const Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space> face_info,
      const unsigned int                                                        n_faces,
      const unsigned int                                                        n_cells,
      const Number                                                              factor_LF,
      const unsigned int                                                        n_faces_per_batch,
      const unsigned int                                                        n_blocks,
      const unsigned int                                                        threads_per_block)
    {
      static_assert(dim == 2 || dim == 3, "only dim = 2, 3");
      static_assert(n_sides == 1 || n_sides == 2, "inner (2) or boundary (1) faces");

      if (n_faces == 0)
        return;

      constexpr int n_q_face = Utilities::pow(n_q, dim - 1);
      // per side and component: values
      constexpr int n_scratch_arrays = n_sides * dim;

      const int nelmt = n_faces;

      const BK3::DG::LaunchParameters launch =
        BK3::DG::launch_parameters<Number>(nelmt,
                                           n_scratch_arrays * n_q_face,
                                           Utilities::pow(n_q, dim - 2),
                                           n_faces_per_batch,
                                           n_blocks,
                                           threads_per_block);
      const int nelmtPerBatch = launch.cells_per_batch;

      const int ssize = n_q * n_q +                                  // co-shape gradients
                        n_scratch_arrays * nelmtPerBatch * n_q_face; // values, derivatives

      const int shmem_size = ssize * sizeof(Number);

      using member_type = Kokkos::TeamPolicy<>::member_type;
      Kokkos::TeamPolicy<> policy(launch.n_blocks, launch.threads_per_block);
      //policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

      Kokkos::parallel_for(
        label, policy, KOKKOS_LAMBDA(member_type team_member) {
          //Number *scratch = (Number *)team_member.team_shmem().get_shmem(shmem_size);

          Number *s_co_shape_gradients = scratch;
          Number *s_values             = s_co_shape_gradients + n_q * n_q;
          Number *s_tangential         = s_values + n_sides * dim * nelmtPerBatch * n_q_face;

          const int component_stride = n_sides * dim * nelmtPerBatch * n_q_face;

          const int threadIdx = team_member.team_rank();
          const int blockSize = team_member.team_size();

          for (int tid = threadIdx; tid < n_q * n_q; tid += blockSize)
            s_co_shape_gradients[tid] = co_shape_gradients[tid];
          team_member.team_barrier();

          for (int eb = team_member.league_rank(); eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch;
               eb += team_member.league_size())
            {
              const int first_face = eb * nelmtPerBatch;
              const int c_nelmtPerBatch =
                (first_face + nelmtPerBatch > nelmt) ? (nelmt - first_face) : nelmtPerBatch;

              // (side s, component c) at (s * dim + c) * block
              const int block = c_nelmtPerBatch * n_q_face;

              const Custom::Parallel::EvaluatorTensorProduct<Custom::Parallel::evaluate_general,
                                                             dim - 1,
                                                             n_q,
                                                             n_q,
                                                             Number>
                eval(team_member,
                     nullptr,
                     nullptr,
                     s_co_shape_gradients,
                     nullptr,
                     n_sides * dim * c_nelmtPerBatch,
                     threadIdx,
                     blockSize);

              for (int tid = threadIdx; tid < block; tid += blockSize)
                {
                  const int f = first_face + tid / n_q_face;
                  const int m = tid % n_q_face;

                  for (int s = 0; s < n_sides; ++s)
                    for (int c = 0; c < dim; ++c)
                      s_values[(s * dim + c) * block + tid] =
                        face_values_at_quads(m,
                                             face_info(f, 2 + s),
                                             std::size_t(c) * n_cells + face_info(f, s));
                }
              team_member.team_barrier();


              // physical normal derivatives, SIPG flux, test contributions
              for (int tid = threadIdx; tid < block; tid += blockSize)
                {
                  const int f = first_face + tid / n_q_face;
                  const int m = tid % n_q_face;

                  const int normal_direction = face_info(f, 2) / 2;

                  Number u[n_sides][dim], normal_derivative[n_sides][dim], piola[n_sides][dim][dim],
                    jac_per_n[n_sides][dim], jxw[n_sides];

                  for (int s = 0; s < n_sides; ++s)
                    {
                      const std::size_t cell = face_info(f, s);

                      jxw[s] = BK3::DG::side_entry(jxw_values, std::size_t(f) * n_q_face + m, s);
                      for (int d = 0; d < dim; ++d)
                        jac_per_n[s][d] =
                          BK3::DG::side_entry(jacobians_times_normal,
                                              (std::size_t(f) * dim + d) * n_q_face + m,
                                              s);
                      for (int i = 0; i < dim; ++i)
                        for (int j = 0; j < dim; ++j)
                          piola[s][i][j] = cell_piola[(cell * dim + i) * dim + j];

                      Number u_ref[dim], normal_derivative_ref[dim];
                      for (int c = 0; c < dim; ++c)
                        {
                          const int i = (s * dim + c) * block + tid;

                          u_ref[c] = s_values[i];

                          // tangential direction t of the face is reference
                          // direction t + (t >= normal_direction)
                          normal_derivative_ref[c] =
                            face_normal_derivatives_at_quads(m,
                                                             face_info(f, 2 + s),
                                                             std::size_t(c) * n_cells + cell) *
                            jac_per_n[s][normal_direction];
                          for (int t = 0; t < dim - 1; ++t)
                            normal_derivative_ref[c] += s_tangential[t * component_stride + i] *
                                                        jac_per_n[s][t + (t >= normal_direction)];
                        }

                      for (int c = 0; c < dim; ++c)
                        {
                          u[s][c]                 = 0;
                          normal_derivative[s][c] = 0;
                          for (int k = 0; k < dim; ++k)
                            {
                              u[s][c] += piola[s][c][k] * u_ref[k];
                              normal_derivative[s][c] += piola[s][c][k] * normal_derivative_ref[k];
                            }
                        }
                    }

                  // physical test contributions, without JxW
                  Number value_test[dim], normal_test[dim];
                  {
                    bool dirichlet = true;
                    if constexpr (n_sides == 1)
                      {
                        dirichlet = face_info(f, 3) != 0;
                      }
                    const Number sigma = penalty_parameters(f);

                    for (int c = 0; c < dim; ++c)
                      {
                        Number solution_jump, average_normal_derivative;
                        if constexpr (n_sides == 2)
                          {
                            solution_jump = u[0][c] - u[1][c];
                            average_normal_derivative =
                              Number(0.5) * (normal_derivative[0][c] + normal_derivative[1][c]);
                          }
                        else
                          {
                            solution_jump = dirichlet ? Number(2) * u[0][c] : Number(0);
                            average_normal_derivative =
                              dirichlet ? normal_derivative[0][c] : Number(0);
                          }

                        value_test[c] =
                          factor_laplace * (solution_jump * sigma - average_normal_derivative);
                        normal_test[c] = -factor_laplace * Number(0.5) * solution_jump;
                      }
                  }

                  // to the reference test functions: transposed Piola, JxW
                  for (int s = 0; s < n_sides; ++s)
                    {
                      const std::size_t cell = face_info(f, s);

                      for (int c = 0; c < dim; ++c)
                        {
                          Number value_ref = 0, normal_ref = 0;
                          for (int k = 0; k < dim; ++k)
                            {
                              value_ref += piola[s][k][c] * value_test[k];
                              normal_ref += piola[s][k][c] * normal_test[k];
                            }
                          value_ref *= (s == 0 ? 1 : -1) * jxw[s];
                          normal_ref *= jxw[s];

                          const int i = (s * dim + c) * block + tid;

                          s_values[i] = value_ref;
                          for (int t = 0; t < dim - 1; ++t)
                            s_tangential[t * component_stride + i] =
                              normal_ref * jac_per_n[s][t + (t >= normal_direction)];

                          face_normal_derivatives_at_quads(m,
                                                           face_info(f, 2 + s),
                                                           std::size_t(c) * n_cells + cell) =
                            normal_ref * jac_per_n[s][normal_direction];
                        }
                    }
                }
              team_member.team_barrier();

              // values += transposed tangential derivatives
              eval.template co_gradient<true, true>(s_tangential, s_values, component_stride);

              for (int tid = threadIdx; tid < block; tid += blockSize)
                {
                  const int f = first_face + tid / n_q_face;
                  const int m = tid % n_q_face;

                  for (int s = 0; s < n_sides; ++s)
                    for (int c = 0; c < dim; ++c)
                      face_values_at_quads(m,
                                           face_info(f, 2 + s),
                                           std::size_t(c) * n_cells + face_info(f, s)) =
                        s_values[(s * dim + c) * block + tid];
                }
              team_member.team_barrier();
            }
        });
      Kokkos::fence();
    }*/

  } // namespace RT
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
