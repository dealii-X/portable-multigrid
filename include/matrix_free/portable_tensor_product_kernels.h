#ifndef kernels_portable_tensor_product_kernels_h
#define kernels_portable_tensor_product_kernels_h

#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>

DEAL_II_NAMESPACE_OPEN

namespace Custom
{
  namespace Parallel
  {

    /**
     * In this namespace, the evaluator routines that evaluate the tensor
     * products are implemented.
     */
    // TODO: for now only the general variant is implemented
    enum EvaluatorVariant
    {
      evaluate_general,
      evaluate_symmetric,
      evaluate_evenodd
    };


    using TeamHandle = Kokkos::TeamPolicy<>::member_type;

    template <typename Number>
    using DeviceView = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>;

    using CellRangeIdView = Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>;

    using DoFIndicesView = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>;



    /**
     * One-dimensional kernel for use by the generic tensor product
     * interpolation as provided by the class EvaluatorTensorProduct,
     * implementing a matrix-vector product along this dimension, controlled by
     * the number of rows and columns and the stride in the input and output
     * arrays, which are embedded into some lexicographic ordering of unknowns
     * in a tensor-product arrangement.
     */
    template <int  n_rows,
              int  n_columns,
              bool contract_over_rows,
              bool add,
              int  stride_in,
              int  stride_out,
              typename Number>
    DEAL_II_HOST_DEVICE inline void
    apply_matrix_vector_product(const Number *matrix, const Number *in, Number *out)
    {
      constexpr int mm = contract_over_rows ? n_rows : n_columns;
      constexpr int nn = contract_over_rows ? n_columns : n_rows;

      Number r_in[mm];
      for (int k = 0; k < mm; ++k)
        r_in[k] = in[k * stride_in];

      for (int q = 0; q < nn; ++q)
        {
          Number sum = 0;
          for (int k = 0; k < mm; ++k)
            {
              const int row = contract_over_rows ? k : q;
              const int col = contract_over_rows ? q : k;
              sum += matrix[row * n_columns + col] * r_in[k];
            }

          if constexpr (add)
            out[q * stride_out] += sum;
          else
            out[q * stride_out] = sum;
        }
    }

    /**
     * Specialized version of apply_matrix_vector_product() that takes the strides as arguments,
     * rather than as template parameters.
     */
    template <int n_rows, int n_columns, bool contract_over_rows, bool add, typename Number>
    DEAL_II_HOST_DEVICE inline void
    apply_matrix_vector_product(const Number *matrix,
                                const Number *in,
                                Number       *out,
                                const int     stride_in,
                                const int     stride_out)
    {
      constexpr int mm = contract_over_rows ? n_rows : n_columns;
      constexpr int nn = contract_over_rows ? n_columns : n_rows;

      // Cache the input fiber in registers once, rather than re-reading
      // shared memory for every output index below.
      Number r_in[mm];
      for (int k = 0; k < mm; ++k)
        r_in[k] = in[k * stride_in];

      for (int q = 0; q < nn; ++q)
        {
          Number sum = 0;
          for (int k = 0; k < mm; ++k)
            {
              const int row = contract_over_rows ? k : q;
              const int col = contract_over_rows ? q : k;
              sum += matrix[row * n_columns + col] * r_in[k];
            }

          if constexpr (add)
            out[q * stride_out] += sum;
          else
            out[q * stride_out] = sum;
        }
    }


    /**
     * Kokkos::View-based overload of apply_matrix_vector_product()
     * above with `matrix`/`in`/`out` passed as Kokkos::Views.
     */
    template <int  n_rows,
              int  n_columns,
              bool contract_over_rows,
              bool add,
              int  stride_in,
              int  stride_out,
              typename ViewTypeMatrix,
              typename ViewTypeIn,
              typename ViewTypeOut,
              typename = std::enable_if_t<Kokkos::is_view<ViewTypeOut>::value>>
    DEAL_II_HOST_DEVICE inline void
    apply_matrix_vector_product(const ViewTypeMatrix matrix, const ViewTypeIn in, ViewTypeOut out)
    {
      using Number = typename ViewTypeOut::non_const_value_type;

      constexpr int mm = contract_over_rows ? n_rows : n_columns;
      constexpr int nn = contract_over_rows ? n_columns : n_rows;

      Number r_in[mm];
      for (int k = 0; k < mm; ++k)
        r_in[k] = in(k * stride_in);

      for (int q = 0; q < nn; ++q)
        {
          Number sum = 0;
          for (int k = 0; k < mm; ++k)
            {
              const int row = contract_over_rows ? k : q;
              const int col = contract_over_rows ? q : k;
              sum += matrix(row * n_columns + col) * r_in[k];
            }

          if constexpr (add)
            out(q * stride_out) += sum;
          else
            out(q * stride_out) = sum;
        }
    }

    /**
     * View-based overload of the runtime-stride apply_matrix_vector_product()
     * above.
     */
    template <int  n_rows,
              int  n_columns,
              bool contract_over_rows,
              bool add,
              typename ViewTypeMatrix,
              typename ViewTypeIn,
              typename ViewTypeOut,
              typename = std::enable_if_t<Kokkos::is_view<ViewTypeOut>::value>>
    DEAL_II_HOST_DEVICE inline void
    apply_matrix_vector_product(const ViewTypeMatrix matrix,
                                const ViewTypeIn     in,
                                ViewTypeOut          out,
                                const int            stride_in,
                                const int            stride_out)
    {
      using Number = typename ViewTypeOut::non_const_value_type;

      constexpr int mm = contract_over_rows ? n_rows : n_columns;
      constexpr int nn = contract_over_rows ? n_columns : n_rows;

      Number r_in[mm];
      for (int k = 0; k < mm; ++k)
        r_in[k] = in(k * stride_in);

      for (int q = 0; q < nn; ++q)
        {
          Number sum = 0;
          for (int k = 0; k < mm; ++k)
            {
              const int row = contract_over_rows ? k : q;
              const int col = contract_over_rows ? q : k;
              sum += matrix(row * n_columns + col) * r_in[k];
            }

          if constexpr (add)
            out(q * stride_out) += sum;
          else
            out(q * stride_out) = sum;
        }
    }



    /**
     * Helper function that applies sum factorization in a specified direction using batched kernel
     * and apply_matrix_vector_product().
     *
     * Sizes of the input and output vectors in 2D:
     * -----------------------------------------------------------
     * direction|  contract_over_rows  |  !contract_over_rows
     * ----------------------------------------------------------
     *      0   |  mm x mm -> nn x mm  |  nn x mm -> mm x mm
     * ----------------------------------------------------------
     *      1   |  mm x nn -> mm x nn  |  mm x nn -> mm x nn
     * ----------------------------------------------------------
     *
     * Sizes of the input and output vectors in 3D:
     * -----------------------------------------------------------------------
     * direction|     contract_over_rows       |      !contract_over_rows
     * -----------------------------------------------------------------------
     *     0    | mm x mm x mm -> nn x mm x mm |  nn x mm x mm -> mm x mm x mm
     * -----------------------------------------------------------------------
     *     1    | nn x mm x mm -> nn x nn x mm |  nn x nn x mm -> nn x mm x mm
     * -----------------------------------------------------------------------
     *     2    | nn x nn x mm -> nn x nn x nn |  nn x nn x nn -> nn x nn x mm
     * -----------------------------------------------------------------------
     */
    template <int  dim,
              int  direction,
              int  n_rows,
              int  n_columns,
              bool contract_over_rows,
              bool add,
              typename Number>
    DEAL_II_HOST_DEVICE inline void
    apply(const TeamHandle &team_member,
          const Number     *matrix,
          const Number     *in,
          Number           *out,
          const int         n_elements_in_current_batch,
          const int         thread_id,
          const int         block_size)
    {
      static_assert(direction >= 0 && direction < dim, "direction must be in [0, dim)");

      // mm: extent of the contracted axis in `in`; nn: extent in `out`.
      constexpr int mm = contract_over_rows ? n_rows : n_columns;
      constexpr int nn = contract_over_rows ? n_columns : n_rows;

      // n_blocks1: combined extent of the already-transformed axes (role <
      // direction, extent n_columns each); n_blocks2: combined extent of
      // the not-yet-transformed axes (role > direction, extent n_rows
      // each). Their product is the per-cell thread count for this call,
      // and (since axes of role < direction are the fastest-varying, per
      // the layout convention above) also the stride between consecutive
      // entries of the fiber each thread owns.
      constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
      constexpr int n_blocks2 = Utilities::pow(n_rows, dim - direction - 1);

      constexpr int n_in_per_elmt  = n_blocks1 * mm * n_blocks2;
      constexpr int n_out_per_elmt = n_blocks1 * nn * n_blocks2;

      for (int tid = thread_id; tid < n_elements_in_current_batch * n_blocks1 * n_blocks2;
           tid += block_size)
        {
          const int e   = tid / (n_blocks1 * n_blocks2);
          const int rem = tid % (n_blocks1 * n_blocks2);
          const int i2  = rem / n_blocks1;
          const int i1  = rem % n_blocks1;

          const Number *in_e  = in + e * n_in_per_elmt + i2 * n_blocks1 * mm + i1;
          Number       *out_e = out + e * n_out_per_elmt + i2 * n_blocks1 * nn + i1;

          apply_matrix_vector_product<n_rows,
                                      n_columns,
                                      contract_over_rows,
                                      add,
                                      n_blocks1,
                                      n_blocks1>(matrix, in_e, out_e);
        }

      team_member.team_barrier();
    }

    /**
     * apply() for axes of different 1d sizes: n_blocks2 is the combined
     * extent of the axes above @p direction (still at dofs), the axes below
     * are at n_columns quadrature points.
     */
    template <int  dim,
              int  direction,
              int  n_rows,
              int  n_columns,
              int  n_blocks2,
              bool contract_over_rows,
              bool add,
              typename Number>
    DEAL_II_HOST_DEVICE inline void
    apply_anisotropic(const TeamHandle &team_member,
                      const Number     *matrix,
                      const Number     *in,
                      Number           *out,
                      const int         n_elements_in_current_batch,
                      const int         thread_id,
                      const int         block_size)
    {
      static_assert(direction >= 0 && direction < dim, "direction must be in [0, dim)");

      constexpr int mm        = contract_over_rows ? n_rows : n_columns;
      constexpr int nn        = contract_over_rows ? n_columns : n_rows;
      constexpr int n_blocks1 = Utilities::pow(n_columns, direction);

      constexpr int n_in_per_elmt  = n_blocks1 * mm * n_blocks2;
      constexpr int n_out_per_elmt = n_blocks1 * nn * n_blocks2;

      for (int tid = thread_id; tid < n_elements_in_current_batch * n_blocks1 * n_blocks2;
           tid += block_size)
        {
          const int e   = tid / (n_blocks1 * n_blocks2);
          const int rem = tid % (n_blocks1 * n_blocks2);
          const int i2  = rem / n_blocks1;
          const int i1  = rem % n_blocks1;

          apply_matrix_vector_product<n_rows,
                                      n_columns,
                                      contract_over_rows,
                                      add,
                                      n_blocks1,
                                      n_blocks1>(matrix,
                                                 in + e * n_in_per_elmt + i2 * n_blocks1 * mm + i1,
                                                 out + e * n_out_per_elmt + i2 * n_blocks1 * nn +
                                                   i1);
        }

      team_member.team_barrier();
    }

    /**
     * View-based overload of apply() above.
     */
    template <int  dim,
              int  direction,
              int  n_rows,
              int  n_columns,
              bool contract_over_rows,
              bool add,
              typename ViewTypeMatrix,
              typename ViewTypeIn,
              typename ViewTypeOut,
              typename = std::enable_if_t<Kokkos::is_view<ViewTypeOut>::value>>
    DEAL_II_HOST_DEVICE inline void
    apply(const TeamHandle    &team_member,
          const ViewTypeMatrix matrix,
          const ViewTypeIn     in,
          ViewTypeOut          out,
          const int            n_elements_in_current_batch)
    {
      static_assert(direction >= 0 && direction < dim, "direction must be in [0, dim)");

      constexpr int mm = contract_over_rows ? n_rows : n_columns;
      constexpr int nn = contract_over_rows ? n_columns : n_rows;

      constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
      constexpr int n_blocks2 = Utilities::pow(n_rows, dim - direction - 1);

      constexpr int n_in_per_elmt  = n_blocks1 * mm * n_blocks2;
      constexpr int n_out_per_elmt = n_blocks1 * nn * n_blocks2;

      Kokkos::parallel_for(
        Kokkos::TeamVectorRange(team_member, n_elements_in_current_batch * n_blocks1 * n_blocks2),
        [&](const int tid)
          {
            const int e   = tid / (n_blocks1 * n_blocks2);
            const int rem = tid % (n_blocks1 * n_blocks2);
            const int i2  = rem / n_blocks1;
            const int i1  = rem % n_blocks1;

            const int in_offset  = e * n_in_per_elmt + i2 * n_blocks1 * mm + i1;
            const int out_offset = e * n_out_per_elmt + i2 * n_blocks1 * nn + i1;

            apply_matrix_vector_product<n_rows,
                                        n_columns,
                                        contract_over_rows,
                                        add,
                                        n_blocks1,
                                        n_blocks1>(
              matrix,
              Kokkos::subview(in, Kokkos::make_pair(in_offset, static_cast<int>(in.extent(0)))),
              Kokkos::subview(out, Kokkos::make_pair(out_offset, static_cast<int>(out.extent(0)))));
          });

      team_member.team_barrier();
    }

    /**
     * Helper function that copies or adds the first N entries of src to
     * dst, depending on the template argument "add".
     */
    template <bool add, typename Number>
    DEAL_II_HOST_DEVICE inline void
    populate_view(const TeamHandle &team_member,
                  Number           *dst,
                  const Number     *src,
                  const int         N,
                  const int         thread_id,
                  const int         block_size)
    {
      for (int tid = thread_id; tid < N; tid += block_size)
        {
          if constexpr (add)
            dst[tid] += src[tid];
          else
            dst[tid] = src[tid];
        }

      team_member.team_barrier();
    }

    /**
     * View-based overload of populate_view() above.
     */
    template <bool add,
              typename ViewTypeOut,
              typename ViewTypeIn,
              typename = std::enable_if_t<Kokkos::is_view<ViewTypeOut>::value>>
    DEAL_II_HOST_DEVICE inline void
    populate_view(const TeamHandle &team_member, ViewTypeOut dst, const ViewTypeIn src, const int N)
    {
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team_member, N),
                           [&](const int tid)
                             {
                               if constexpr (add)
                                 dst(tid) += src(tid);
                               else
                                 dst(tid) = src(tid);
                             });

      team_member.team_barrier();
    }



    /**
     * Generic evaluator framework.
     */
    template <EvaluatorVariant variant, int dim, int n_rows, int n_columns, typename Number>
    struct EvaluatorTensorProduct
    {};

    /**
     * Internal evaluator for 1d-3d shape function using the tensor product form
     * of the basis functions.
     */
    template <int dim, int n_rows, int n_columns, typename Number>
    struct EvaluatorTensorProduct<evaluate_general, dim, n_rows, n_columns, Number>
    {
    public:
      DEAL_II_HOST_DEVICE
      EvaluatorTensorProduct(const TeamHandle &team_member,
                             const Number     *shape_values,
                             const Number     *shape_gradients,
                             const Number     *co_shape_gradients,
                             Number           *temp,
                             const int         n_elements_in_current_batch,
                             const int         thread_id,
                             const int         block_size)
        : team_member(team_member)
        , shape_values(shape_values)
        , shape_gradients(shape_gradients)
        , co_shape_gradients(co_shape_gradients)
        , temp(temp)
        , n_elements_in_current_batch(n_elements_in_current_batch)
        , thread_id(thread_id)
        , block_size(block_size)
      {}

      /**
       * Evaluate/integrate the values of a finite element function at the
       * quadrature points for a given @p direction.
       */
      template <int direction, bool dof_to_quad, bool add, bool in_place = false>
      DEAL_II_HOST_DEVICE void
      value(const Number *in, Number *out) const
      {
        if constexpr (in_place)
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, false>(
              team_member,
              shape_values,
              in,
              temp,
              n_elements_in_current_batch,
              thread_id,
              block_size);

            constexpr int nn        = dof_to_quad ? n_columns : n_rows;
            constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
            constexpr int n_blocks2 = Utilities::pow(n_rows, dim - direction - 1);

            populate_view<add>(team_member,
                               out,
                               temp,
                               n_elements_in_current_batch * n_blocks1 * nn * n_blocks2,
                               thread_id,
                               block_size);
          }
        else
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, add>(team_member,
                                                                       shape_values,
                                                                       in,
                                                                       out,
                                                                       n_elements_in_current_batch,
                                                                       thread_id,
                                                                       block_size);
          }
      }

      /**
       * Evaluate/integrate the gradient of a finite element function at the
       * quadrature points for a given @p direction.
       */
      template <int direction, bool dof_to_quad, bool add, bool in_place = false>
      DEAL_II_HOST_DEVICE void
      derivative(const Number *in, Number *out) const
      {
        if constexpr (in_place)
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, false>(
              team_member,
              shape_gradients,
              in,
              temp,
              n_elements_in_current_batch,
              thread_id,
              block_size);

            constexpr int nn        = dof_to_quad ? n_columns : n_rows;
            constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
            constexpr int n_blocks2 = Utilities::pow(n_rows, dim - direction - 1);

            populate_view<add>(team_member,
                               out,
                               temp,
                               n_elements_in_current_batch * n_blocks1 * nn * n_blocks2,
                               thread_id,
                               block_size);
          }
        else
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, add>(team_member,
                                                                       shape_gradients,
                                                                       in,
                                                                       out,
                                                                       n_elements_in_current_batch,
                                                                       thread_id,
                                                                       block_size);
          }
      }

      /**
       * Evaluate the gradient of a finite element function at the quadrature
       * points for a given @p direction for collocation methods.
       */
      template <int direction, bool dof_to_quad, bool add, bool in_place = false>
      DEAL_II_HOST_DEVICE void
      co_derivative(const Number *in, Number *out) const
      {
        if constexpr (in_place)
          {
            apply<dim, direction, n_columns, n_columns, dof_to_quad, false>(
              team_member,
              co_shape_gradients,
              in,
              temp,
              n_elements_in_current_batch,
              thread_id,
              block_size);

            constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
            constexpr int n_blocks2 = Utilities::pow(n_columns, dim - direction - 1);

            populate_view<add>(team_member,
                               out,
                               temp,
                               n_elements_in_current_batch * n_blocks1 * n_columns * n_blocks2,
                               thread_id,
                               block_size);
          }
        else
          {
            apply<dim, direction, n_columns, n_columns, dof_to_quad, add>(
              team_member,
              co_shape_gradients,
              in,
              out,
              n_elements_in_current_batch,
              thread_id,
              block_size);
          }
      }

      /**
       * Evaluate (transpose = false) or integrate (transpose = true) the
       * full gradient (all `dim` components at once) in the collocation
       * space, mirroring deal.II's Portable EvaluatorTensorProduct::
       * co_gradient(). It fuses what would otherwise be `dim` separate
       * direction-by-direction co_derivative() calls into a single pass with
       * one register-cached read of `in` per output quadrature point.
       * transpose = false broadcasts one scalar field into `dim` gradient
       * components; transpose = true is the adjoint, it reduces `dim`
       * gradient components back into one scalar field.
       *
       * Gradient component d of the batch starts at
       * gradients + d * component_stride.
       */
      template <bool transpose, bool add>
      DEAL_II_HOST_DEVICE void
      co_gradient(const Number *in, Number *out, const int component_stride) const
      {
        static_assert(dim >= 1, "dim must be at least 1");

        constexpr int n_q_points        = Utilities::pow(n_columns, dim);
        constexpr int co_dimension_size = Utilities::pow(n_columns, dim - 1);

        for (int tid = thread_id; tid < n_elements_in_current_batch * co_dimension_size;
             tid += block_size)
          {
            const int elmnt_idx = tid / co_dimension_size;
            const int reminder  = tid % co_dimension_size;

            // The main two-nested loop below follows the sum-factorization
            // layout of the last (dim-1) direction. We cache in registers
            // what varies only in the inner-most loop over 'n', but stays
            // constant in the outer loop over 'last', namely
            // co_shape_gradients for directions 0,1,...,dim-2, and the in
            // values in the last (dim-1) direction.
            Kokkos::Array<int, dim - 1> idx_d, stride_d;
            Number                      reg[dim][n_columns];

            for (int d = 0; d < dim - 1; ++d)
              {
                stride_d[d] = Utilities::pow(n_columns, d);
                idx_d[d]    = (reminder / stride_d[d]) % n_columns;

                for (int n = 0; n < n_columns; ++n)
                  {
                    if constexpr (!transpose)
                      {
                        reg[d][n] = co_shape_gradients[n * n_columns + idx_d[d]];
                      }
                    else
                      {
                        reg[d][n] = co_shape_gradients[idx_d[d] * n_columns + n];
                      }
                  }
              }

            for (int n = 0; n < n_columns; ++n)
              {
                const int point = elmnt_idx * n_q_points + reminder + n * co_dimension_size;
                if constexpr (!transpose)
                  {
                    reg[dim - 1][n] = in[point];
                  }
                else
                  {
                    reg[dim - 1][n] = in[(dim - 1) * component_stride + point];
                  }
              }

            // main loop following the sum-factorization layout of the last
            // (dim-1) direction
            for (int last = 0; last < n_columns; ++last)
              {
                const int q_point = elmnt_idx * n_q_points + reminder + last * co_dimension_size;

                if constexpr (!transpose)
                  {
                    Number result[dim];
                    for (int d = 0; d < dim - 1; ++d)
                      {
                        const int in_base = q_point - idx_d[d] * stride_d[d];

                        Number res_d = 0;
                        for (int n = 0; n < n_columns; ++n)
                          res_d += reg[d][n] * in[in_base + n * stride_d[d]];
                        result[d] = res_d;
                      }
                    {
                      Number res_d = 0;
                      for (int n = 0; n < n_columns; ++n)
                        res_d += co_shape_gradients[n * n_columns + last] * reg[dim - 1][n];
                      result[dim - 1] = res_d;
                    }

                    for (int d = 0; d < dim; ++d)
                      {
                        if constexpr (add)
                          {
                            out[d * component_stride + q_point] += result[d];
                          }
                        else
                          {
                            out[d * component_stride + q_point] = result[d];
                          }
                      }
                  }
                else
                  {
                    Number result = 0;
                    for (int d = 0; d < dim - 1; ++d)
                      {
                        const int grad_base =
                          d * component_stride + q_point - idx_d[d] * stride_d[d];

                        for (int n = 0; n < n_columns; ++n)
                          result += in[grad_base + n * stride_d[d]] * reg[d][n];
                      }
                    for (int n = 0; n < n_columns; ++n)
                      result += reg[dim - 1][n] * co_shape_gradients[last * n_columns + n];

                    if constexpr (add)
                      {
                        out[q_point] += result;
                      }
                    else
                      {
                        out[q_point] = result;
                      }
                  }
              }
          }

        team_member.team_barrier();
      }

      /**
       * Evaluate the full gradient in the collocation space and multiply it
       * by a tensor T at every quadrature point, in one pass:
       * out[d1] = sum_d2 T(d1, d2) grad_d2(in). Same loop structure as
       * co_gradient<false, false>(); T is read once per point.
       *
       * T is stored per cell, component-major: component c of the point q
       * of cell e of the batch at tensor[(e * n_components + c) * n_q_points
       * + q], with `tensor` pointing to the first cell of the batch.
       * is_tensor_symmetric = true: n_components = dim(dim+1)/2, the upper
       * triangle row by row; false: n_components = dim*dim, row-major.
       *
       * Gradient component d of the batch starts at
       * out + d * component_stride.
       */
      template <bool is_tensor_symmetric>
      DEAL_II_HOST_DEVICE void
      co_gradient_and_multiply_tensor(const Number *in,
                                      Number       *out,
                                      const int     component_stride,
                                      const Number *tensor) const
      {
        static_assert(dim >= 1, "dim must be at least 1");

        constexpr int n_q_points        = Utilities::pow(n_columns, dim);
        constexpr int co_dimension_size = Utilities::pow(n_columns, dim - 1);
        constexpr int n_components      = is_tensor_symmetric ? (dim * (dim + 1)) / 2 : dim * dim;

        for (int tid = thread_id; tid < n_elements_in_current_batch * co_dimension_size;
             tid += block_size)
          {
            const int elmnt_idx = tid / co_dimension_size;
            const int reminder  = tid % co_dimension_size;

            const Number *tensor_e =
              tensor + static_cast<std::size_t>(elmnt_idx) * n_components * n_q_points;

            // Cache in registers what varies only in the inner-most loop over
            // 'n' but stays constant in the outer loop over 'last':
            // co_shape_gradients for directions 0,1,...,dim-2, and the in
            // values in the last (dim-1) direction.
            Kokkos::Array<int, dim - 1> idx_d, stride_d;
            Number                      reg[dim][n_columns];

            for (int d = 0; d < dim - 1; ++d)
              {
                stride_d[d] = Utilities::pow(n_columns, d);
                idx_d[d]    = (reminder / stride_d[d]) % n_columns;

                for (int n = 0; n < n_columns; ++n)
                  reg[d][n] = co_shape_gradients[n * n_columns + idx_d[d]];
              }

            for (int n = 0; n < n_columns; ++n)
              reg[dim - 1][n] = in[elmnt_idx * n_q_points + reminder + n * co_dimension_size];

            // main loop following the sum-factorization layout of the last
            // (dim-1) direction
            for (int last = 0; last < n_columns; ++last)
              {
                const int q_cell  = reminder + last * co_dimension_size;
                const int q_point = elmnt_idx * n_q_points + q_cell;

                Number grad[dim];
                for (int d = 0; d < dim - 1; ++d)
                  {
                    const int in_base = q_point - idx_d[d] * stride_d[d];

                    Number res_d = 0;
                    for (int n = 0; n < n_columns; ++n)
                      res_d += reg[d][n] * in[in_base + n * stride_d[d]];
                    grad[d] = res_d;
                  }
                {
                  Number res_d = 0;
                  for (int n = 0; n < n_columns; ++n)
                    res_d += co_shape_gradients[n * n_columns + last] * reg[dim - 1][n];
                  grad[dim - 1] = res_d;
                }

                // each stored component read once
                Number T[dim][dim];
                int    component = 0;
                for (int d1 = 0; d1 < dim; ++d1)
                  for (int d2 = (is_tensor_symmetric ? d1 : 0); d2 < dim; ++d2)
                    {
                      const Number value = tensor_e[component * n_q_points + q_cell];
                      T[d1][d2]          = value;
                      if (is_tensor_symmetric)
                        T[d2][d1] = value;
                      ++component;
                    }

                for (int d1 = 0; d1 < dim; ++d1)
                  {
                    Number result = 0;
                    for (int d2 = 0; d2 < dim; ++d2)
                      result += T[d1][d2] * grad[d2];
                    out[d1 * component_stride + q_point] = result;
                  }
              }
          }

        team_member.team_barrier();
      }

    private:
      const TeamHandle &team_member;
      const Number     *shape_values;
      const Number     *shape_gradients;
      const Number     *co_shape_gradients;
      Number           *temp;
      const int         n_elements_in_current_batch;
      const int         thread_id;
      const int         block_size;
    };



    /**
     * Values of one component of a Raviart-Thomas element, as deal.II's
     * EvaluatorTensorProductAnisotropic: fe_degree + 1 basis functions along
     * @p normal_direction, fe_degree along the others.
     */
    template <int dim, int fe_degree, int n_q_points_1d, int normal_direction, typename Number>
    struct EvaluatorTensorProductAnisotropic
    {
      static_assert(normal_direction >= 0 && normal_direction < dim, "normal_direction < dim");

      DEAL_II_HOST_DEVICE
      EvaluatorTensorProductAnisotropic(const TeamHandle &team_member,
                                        const Number     *shape_values_normal,
                                        const Number     *shape_values_tangential,
                                        const int         n_elements_in_current_batch,
                                        const int         thread_id,
                                        const int         block_size)
        : team_member(team_member)
        , shape_values_normal(shape_values_normal)
        , shape_values_tangential(shape_values_tangential)
        , n_elements_in_current_batch(n_elements_in_current_batch)
        , thread_id(thread_id)
        , block_size(block_size)
      {}

      /**
       * Evaluate/integrate the values for a given @p direction.
       */
      template <int direction, bool dof_to_quad, bool add>
      DEAL_II_HOST_DEVICE void
      value(const Number *in, Number *out) const
      {
        constexpr int n_rows = n_dofs_1d(direction);

        constexpr int n_blocks2 = n_dofs_above(direction);

        apply_anisotropic<dim, direction, n_rows, n_q_points_1d, n_blocks2, dof_to_quad, add>(
          team_member,
          (direction == normal_direction) ? shape_values_normal : shape_values_tangential,
          in,
          out,
          n_elements_in_current_batch,
          thread_id,
          block_size);
      }

      DEAL_II_HOST_DEVICE static constexpr int
      n_dofs_1d(const int direction)
      {
        return (direction == normal_direction) ? fe_degree + 1 : fe_degree;
      }

      // combined dof extent of the axes above direction
      DEAL_II_HOST_DEVICE static constexpr int
      n_dofs_above(const int direction)
      {
        int n = 1;
        for (int d = direction + 1; d < dim; ++d)
          n *= n_dofs_1d(d);
        return n;
      }

    private:
      const TeamHandle &team_member;
      const Number     *shape_values_normal;
      const Number     *shape_values_tangential;
      const int         n_elements_in_current_batch;
      const int         thread_id;
      const int         block_size;
    };



    /**
     * Kokkos::View-based counterpart of EvaluatorTensorProduct with
     * shape_values/shape_gradients/co_shape_gradients/temp, and
     * the per-call in/out buffers, are all Kokkos::Views.
     */
    template <EvaluatorVariant variant,
              int              dim,
              int              n_rows,
              int              n_columns,
              typename Number,
              typename ShapeDataType = Kokkos::View<
                Number *,
                MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                Kokkos::MemoryTraits<Kokkos::Unmanaged>>>
    struct EvaluatorTensorProductView
    {};

    template <int dim, int n_rows, int n_columns, typename Number, typename ShapeDataType>
    struct EvaluatorTensorProductView<evaluate_general,
                                      dim,
                                      n_rows,
                                      n_columns,
                                      Number,
                                      ShapeDataType>
    {
    public:
      using SharedView =
        Kokkos::View<Number *,
                     MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

      DEAL_II_HOST_DEVICE
      EvaluatorTensorProductView(const TeamHandle &team_member,
                                 ShapeDataType     shape_values,
                                 ShapeDataType     shape_gradients,
                                 ShapeDataType     co_shape_gradients,
                                 SharedView        temp,
                                 const int         n_elements_in_current_batch)
        : team_member(team_member)
        , shape_values(shape_values)
        , shape_gradients(shape_gradients)
        , co_shape_gradients(co_shape_gradients)
        , temp(temp)
        , n_elements_in_current_batch(n_elements_in_current_batch)
      {}

      /**
       * Evaluate/integrate the values of a finite element function at the
       * quadrature points for a given @p direction.
       */
      template <int  direction,
                bool dof_to_quad,
                bool add,
                bool in_place = false,
                typename ViewTypeIn,
                typename ViewTypeOut>
      DEAL_II_HOST_DEVICE void
      value(const ViewTypeIn in, ViewTypeOut out) const
      {
        if constexpr (in_place)
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, false>(
              team_member, shape_values, in, temp, n_elements_in_current_batch);

            constexpr int nn        = dof_to_quad ? n_columns : n_rows;
            constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
            constexpr int n_blocks2 = Utilities::pow(n_rows, dim - direction - 1);

            populate_view<add>(team_member,
                               out,
                               temp,
                               n_elements_in_current_batch * n_blocks1 * nn * n_blocks2);
          }
        else
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, add>(
              team_member, shape_values, in, out, n_elements_in_current_batch);
          }
      }

      /**
       * Evaluate/integrate the gradient of a finite element function at the
       * quadrature points for a given @p direction.
       */
      template <int  direction,
                bool dof_to_quad,
                bool add,
                bool in_place = false,
                typename ViewTypeIn,
                typename ViewTypeOut>
      DEAL_II_HOST_DEVICE void
      derivative(const ViewTypeIn in, ViewTypeOut out) const
      {
        if constexpr (in_place)
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, false>(
              team_member, shape_gradients, in, temp, n_elements_in_current_batch);

            constexpr int nn        = dof_to_quad ? n_columns : n_rows;
            constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
            constexpr int n_blocks2 = Utilities::pow(n_rows, dim - direction - 1);

            populate_view<add>(team_member,
                               out,
                               temp,
                               n_elements_in_current_batch * n_blocks1 * nn * n_blocks2);
          }
        else
          {
            apply<dim, direction, n_rows, n_columns, dof_to_quad, add>(
              team_member, shape_gradients, in, out, n_elements_in_current_batch);
          }
      }

      /**
       * Evaluate the gradient of a finite element function at the quadrature
       * points for a given @p direction for collocation methods.
       */
      template <int  direction,
                bool dof_to_quad,
                bool add,
                bool in_place = false,
                typename ViewTypeIn,
                typename ViewTypeOut>
      DEAL_II_HOST_DEVICE void
      co_derivative(const ViewTypeIn in, ViewTypeOut out) const
      {
        if constexpr (in_place)
          {
            apply<dim, direction, n_columns, n_columns, dof_to_quad, false>(
              team_member, co_shape_gradients, in, temp, n_elements_in_current_batch);

            constexpr int n_blocks1 = Utilities::pow(n_columns, direction);
            constexpr int n_blocks2 = Utilities::pow(n_columns, dim - direction - 1);

            populate_view<add>(team_member,
                               out,
                               temp,
                               n_elements_in_current_batch * n_blocks1 * n_columns * n_blocks2);
          }
        else
          {
            apply<dim, direction, n_columns, n_columns, dof_to_quad, add>(
              team_member, co_shape_gradients, in, out, n_elements_in_current_batch);
          }
      }

      /**
       * Evaluate (transpose = false) or integrate (transpose = true) the
       * full gradient (all `dim` components at once) of a
       * collocation-space finite element function, fusing what would
       * otherwise be `dim` separate direction-by-direction co_derivative()
       * calls into a single pass with one register-cached read of `in`
       * per output quadrature point. transpose = false broadcasts one
       * scalar field into `dim` gradient components (the forward,
       * evaluate_gradients() case); transpose = true is the adjoint -- it
       * reduces `dim` gradient components back into one scalar field (the
       * integrate_gradients() case).
       */
      template <bool transpose, bool add = false, typename ViewTypeIn, typename ViewTypeOut>
      DEAL_II_HOST_DEVICE void
      co_gradient(const ViewTypeIn in, ViewTypeOut out) const
      {
        static_assert(dim >= 1, "dim must be at least 1");
        static_assert(ViewTypeIn::rank == (transpose ? 2 : 1),
                      "in must be the values (1D) for evaluate_gradients (transpose = "
                      "false), or the gradients (2D) for integrate_gradients (transpose "
                      "= true).");
        static_assert(ViewTypeOut::rank == (transpose ? 1 : 2),
                      "out must be the gradients (2D) for evaluate_gradients (transpose "
                      "= false), or the values (1D) for integrate_gradients (transpose "
                      "= true).");

        constexpr int n_q_points        = Utilities::pow(n_columns, dim);
        constexpr int co_dimension_size = Utilities::pow(n_columns, dim - 1);

        Kokkos::parallel_for(
          Kokkos::TeamVectorRange(team_member, n_elements_in_current_batch * co_dimension_size),
          [&](const int tid)
            {
              const int elmnt_idx = tid / co_dimension_size;
              const int reminder  = tid % co_dimension_size;

              Kokkos::Array<int, dim - 1> idx_d, stride_d;
              Number                      reg[dim][n_columns];

              for (int d = 0; d < dim - 1; ++d)
                {
                  stride_d[d] = Utilities::pow(n_columns, d);
                  idx_d[d]    = (reminder / stride_d[d]) % n_columns;
                  for (int n = 0; n < n_columns; ++n)
                    {
                      if constexpr (!transpose)
                        reg[d][n] = co_shape_gradients(n * n_columns + idx_d[d]);
                      else
                        reg[d][n] = co_shape_gradients(idx_d[d] * n_columns + n);
                    }
                }

              for (int n = 0; n < n_columns; ++n)
                {
                  if constexpr (!transpose)
                    reg[dim - 1][n] = in(elmnt_idx * n_q_points + reminder + n * co_dimension_size);
                  else
                    reg[dim - 1][n] =
                      in(elmnt_idx * n_q_points + reminder + n * co_dimension_size, dim - 1);
                }

              for (int last = 0; last < n_columns; ++last)
                {
                  const int q_point = reminder + last * co_dimension_size;

                  if constexpr (!transpose)
                    {
                      Number result[dim];
                      for (int d = 0; d < dim - 1; ++d)
                        {
                          const int q_point_base = q_point - idx_d[d] * stride_d[d];
                          const int in_base      = elmnt_idx * n_q_points + q_point_base;

                          Number res_d = 0;
                          for (int n = 0; n < n_columns; ++n)
                            res_d += reg[d][n] * in(in_base + n * stride_d[d]);
                          result[d] = res_d;
                        }
                      {
                        Number res_d = 0;
                        for (int n = 0; n < n_columns; ++n)
                          res_d += co_shape_gradients(n * n_columns + last) * reg[dim - 1][n];
                        result[dim - 1] = res_d;
                      }

                      for (int d = 0; d < dim; ++d)
                        {
                          if constexpr (add)
                            out(elmnt_idx * n_q_points + q_point, d) += result[d];
                          else
                            out(elmnt_idx * n_q_points + q_point, d) = result[d];
                        }
                    }
                  else
                    {
                      Number result = 0;
                      for (int d = 0; d < dim - 1; ++d)
                        {
                          const int point_base = q_point - idx_d[d] * stride_d[d];
                          const int grad_row   = elmnt_idx * n_q_points + point_base;

                          for (int n = 0; n < n_columns; ++n)
                            result += in(grad_row + n * stride_d[d], d) * reg[d][n];
                        }
                      for (int n = 0; n < n_columns; ++n)
                        result += reg[dim - 1][n] * co_shape_gradients(last * n_columns + n);

                      if constexpr (add)
                        out(elmnt_idx * n_q_points + q_point) += result;
                      else
                        out(elmnt_idx * n_q_points + q_point) = result;
                    }
                }
            });

        team_member.team_barrier();
      }

    private:
      const TeamHandle &team_member;
      ShapeDataType     shape_values;
      ShapeDataType     shape_gradients;
      ShapeDataType     co_shape_gradients;
      SharedView        temp;
      const int         n_elements_in_current_batch;
    };
  } // namespace Parallel
} // namespace Custom

DEAL_II_NAMESPACE_CLOSE

#endif
