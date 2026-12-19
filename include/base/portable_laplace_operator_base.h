#ifndef portable_laplace_operator_base_h
#define portable_laplace_operator_base_h

#include <deal.II/base/enable_observer_pointer.h>
#include <deal.II/base/memory_space.h>

#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

#include "base/portable_operator_info_base.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // Operator interface for both backends: VectorType is a distributed vector
  // in MemorySpace::Default (portable operators) or MemorySpace::Host (CPU
  // operators).
  template <int dim, typename VectorType>
  class LaplaceOperatorBase : public OperatorInfoBase<dim>
  {
  public:
    using value_type = typename VectorType::value_type;

    virtual ~LaplaceOperatorBase() = default;

    virtual void
    vmult(VectorType &dst, const VectorType &src) const = 0;

    virtual void
    vmult_dummy(VectorType       &dst,
                const VectorType &src,
                const bool        ghost_exchange_on,
                const bool        computation_on) const = 0;

    virtual void
    Tvmult(VectorType &dst, const VectorType &src) const = 0;

    virtual void
    initialize_dof_vector(VectorType &vec) const = 0;

    virtual void
    compute_diagonal() = 0;

    virtual std::shared_ptr<DiagonalMatrix<VectorType>>
    get_matrix_diagonal_inverse() const = 0;

    virtual types::global_dof_index
    m() const = 0;

    virtual types::global_dof_index
    n() const = 0;

    virtual value_type
    el(const types::global_dof_index row, const types::global_dof_index col) const = 0;

    // Whether vmult_chebyshev_update() is available (see
    // Portable::PreconditionChebyshevFused). Default false.
    virtual bool
    supports_vmult_chebyshev_update() const
    {
      return false;
    }

    // One step of a Chebyshev iteration with the matrix-vector product fused
    // into the vector update, for all locally owned i:
    //   x_old[i] <- factor2 * (P^{-1} (rhs - A x))[i]
    //               + (1 + factor1) * x[i] - factor1 * x_old[i],
    // the last term only with use_old (otherwise x_old is not read). P^{-1}
    // is the point Jacobi with *diagonal_inverse, or with diagonal_inverse
    // == nullptr the block Jacobi of apply_block_jacobi().
    virtual void
    vmult_chebyshev_update(VectorType       &x_old,
                           const VectorType &x,
                           const VectorType &rhs,
                           const VectorType *diagonal_inverse,
                           const value_type  factor1,
                           const value_type  factor2,
                           const bool        use_old) const
    {
      (void)x_old;
      (void)x;
      (void)rhs;
      (void)diagonal_inverse;
      (void)factor1;
      (void)factor2;
      (void)use_old;
      AssertThrow(false, ExcNotImplemented());
    }

    // Whether vmult_residual_and_restrict() is available. Default false.
    virtual bool
    supports_residual_restriction() const
    {
      return false;
    }

    // coarse += R (rhs - A solution), with the restriction R of the transfer
    // to the next coarser level, in a single pass (the residual is not stored)
    virtual void
    vmult_residual_and_restrict(VectorType       &coarse,
                                const VectorType &rhs,
                                const VectorType &solution) const
    {
      (void)coarse;
      (void)rhs;
      (void)solution;
      AssertThrow(false, ExcNotImplemented());
    }

    // Whether apply_block_jacobi() is available. Default false.
    virtual bool
    supports_block_jacobi() const
    {
      return false;
    }

    // dst = P^{-1} src with an element-wise block-Jacobi preconditioner P
    virtual void
    apply_block_jacobi(VectorType &dst, const VectorType &src) const
    {
      (void)dst;
      (void)src;
      AssertThrow(false, ExcNotImplemented());
    }

    // get_dof_handler(), get_colored_graph(), get_vector_partitioner() and
    // use_overlap_communication_computation() are inherited from
    // OperatorInfoBase<dim>.
  };

  class OperatorDispatchFactory
  {
  public:
    static constexpr unsigned int max_degree = 9;

    template <typename OperatorRunner>
    static bool
    dispatch(const unsigned int runtime_degree, OperatorRunner &runner)
    {
      return recursive_dispatch<OperatorRunner, max_degree>(runtime_degree, runner);
    }

  private:
    template <typename OperatorRunner, unsigned int degree>
    static bool
    recursive_dispatch(const unsigned int runtime_degree, OperatorRunner &runner)
    {
      if (runtime_degree == degree)
        {
          runner.template run<degree>();
          return true;
        }
      else if constexpr (degree > 1)
        {
          return recursive_dispatch<OperatorRunner, degree - 1>(runtime_degree, runner);
        }
      else
        {
          return false;
        }
    }
  };

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
