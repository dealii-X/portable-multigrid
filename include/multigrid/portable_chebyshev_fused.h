#ifndef portable_chebyshev_fused_h
#define portable_chebyshev_fused_h

#include <deal.II/base/memory_space.h>

#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>

#include <Kokkos_Core.hpp>

#include <cmath>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // x = factor * diagonal_inverse * rhs on the locally owned entries, the
  // first step of PreconditionChebyshevFused::vmult()
  template <typename Number>
  void
  chebyshev_first_step(LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &x,
                       const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
                       const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>
                                   &diagonal_inverse,
                       const Number factor)
  {
    Number       *x_ptr    = x.get_values();
    const Number *rhs_ptr  = rhs.get_values();
    const Number *diag_ptr = diagonal_inverse.get_values();

    using ExecSpace = MemorySpace::Default::kokkos_space::execution_space;
    Kokkos::parallel_for(
      "PreconditionChebyshevFused::first_step",
      Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<types::global_dof_index>>(
        0, x.locally_owned_size()),
      KOKKOS_LAMBDA(const types::global_dof_index i) {
        x_ptr[i] = diag_ptr[i] * factor * rhs_ptr[i];
      });
    Kokkos::fence();
  }



  // The block-Jacobi preconditioner of a matrix (apply_block_jacobi()) as a
  // preconditioner object for deal.II's PreconditionChebyshev
  template <typename MatrixType, typename VectorType>
  class BlockJacobiPreconditioner
  {
  public:
    BlockJacobiPreconditioner(const MatrixType &matrix)
      : matrix(&matrix)
    {}

    void
    vmult(VectorType &dst, const VectorType &src) const
    {
      matrix->apply_block_jacobi(dst, src);
    }

    void
    Tvmult(VectorType &dst, const VectorType &src) const
    {
      matrix->apply_block_jacobi(dst, src);
    }

  private:
    const MatrixType *matrix;
  };



  // Chebyshev smoother with the same interface (AdditionalData, initialize(),
  // vmult(), step()) and the same iteration as deal.II's
  // PreconditionChebyshev with a DiagonalMatrix preconditioner. When the
  // matrix supports it (MatrixType::supports_vmult_chebyshev_update()), each
  // Chebyshev step is one call of MatrixType::vmult_chebyshev_update(), i.e.,
  // the vector update runs inside the matrix-vector product: per step and DoF
  // 5 instead of 8 vector accesses (x, rhs, D^{-1}, x_old read, x_new written
  // instead of: x read, A x written; then A x, x, rhs, D^{-1}, x_old read,
  // x_new written), and no separate update kernel.
  //
  // Otherwise, and for the solver mode (degree numbers::invalid_unsigned_int)
  // or other preconditioners, all calls go to deal.II's PreconditionChebyshev.
  // The eigenvalue estimate is always deal.II's, on the first call of
  // vmult()/step(), with its right-hand side as in deal.II.
  //
  // With use_block_jacobi and a matrix that supports it
  // (supports_block_jacobi()), the inner preconditioner is the matrix's
  // element-wise block Jacobi instead of the point Jacobi of
  // AdditionalData::preconditioner, both for the eigenvalue estimate and the
  // iteration (fused or through deal.II's PreconditionChebyshev with
  // BlockJacobiPreconditioner).
  //
  // Not supported (fall back to deal.II): compute_final_norm-style residual
  // norms, Tvmult()/Tstep().
  template <typename MatrixType, typename VectorType>
  class PreconditionChebyshevFused
  {
  public:
    using BaseType       = PreconditionChebyshev<MatrixType, VectorType>;
    using AdditionalData = typename BaseType::AdditionalData;
    using Number         = typename VectorType::value_type;
    using BlockType =
      PreconditionChebyshev<MatrixType,
                            VectorType,
                            BlockJacobiPreconditioner<MatrixType, VectorType>>;

    // allow_fused = false: always deal.II's PreconditionChebyshev
    void
    initialize(const MatrixType     &matrix,
               const AdditionalData &additional_data,
               const bool            allow_fused        = true,
               const bool            use_block_jacobi_in = false)
    {
      matrix_ptr                  = &matrix;
      data                        = additional_data;
      eigenvalues_are_initialized = false;
      use_block_jacobi            = use_block_jacobi_in && matrix.supports_block_jacobi();

      if (use_block_jacobi)
        {
          typename BlockType::AdditionalData block_data;
          block_data.degree              = data.degree;
          block_data.smoothing_range     = data.smoothing_range;
          block_data.eig_cg_n_iterations = data.eig_cg_n_iterations;
          block_data.eig_cg_residual     = data.eig_cg_residual;
          block_data.max_eigenvalue      = data.max_eigenvalue;
          block_data.safety_factor       = data.safety_factor;
          block_data.eigenvalue_algorithm =
            static_cast<decltype(block_data.eigenvalue_algorithm)>(data.eigenvalue_algorithm);
          block_data.polynomial_type =
            static_cast<decltype(block_data.polynomial_type)>(data.polynomial_type);
          block_data.preconditioner =
            std::make_shared<BlockJacobiPreconditioner<MatrixType, VectorType>>(matrix);
          chebyshev_block.initialize(matrix, block_data);
        }
      else
        chebyshev.initialize(matrix, additional_data);

      fused = allow_fused && matrix.supports_vmult_chebyshev_update() &&
              (use_block_jacobi || data.preconditioner != nullptr) &&
              data.degree != numbers::invalid_unsigned_int && data.degree > 0;
    }

    // whether the inner preconditioner is the block Jacobi
    bool
    uses_block_jacobi() const
    {
      return use_block_jacobi;
    }

    // whether the Chebyshev steps are fused into the matrix-vector product
    bool
    is_fused() const
    {
      return fused;
    }

    void
    vmult(VectorType &dst, const VectorType &src) const
    {
      if (fused)
        apply(/*zero_out_dst*/ true, src, dst);
      else if (use_block_jacobi)
        chebyshev_block.vmult(dst, src);
      else
        chebyshev.vmult(dst, src);
    }

    void
    step(VectorType &dst, const VectorType &src) const
    {
      if (fused)
        apply(/*zero_out_dst*/ false, src, dst);
      else if (use_block_jacobi)
        chebyshev_block.step(dst, src);
      else
        chebyshev.step(dst, src);
    }

    void
    Tvmult(VectorType &dst, const VectorType &src) const
    {
      if (use_block_jacobi)
        chebyshev_block.Tvmult(dst, src);
      else
        chebyshev.Tvmult(dst, src);
    }

    void
    Tstep(VectorType &dst, const VectorType &src) const
    {
      if (use_block_jacobi)
        chebyshev_block.Tstep(dst, src);
      else
        chebyshev.Tstep(dst, src);
    }

  private:
    // the iteration of PreconditionChebyshev::apply_internal()
    void
    apply(const bool zero_out_dst, const VectorType &rhs, VectorType &solution) const
    {
      if (!eigenvalues_are_initialized)
        estimate_eigenvalues(rhs);

      const bool fourth_kind =
        data.polynomial_type == AdditionalData::PolynomialType::fourth_kind;
      // nullptr: the block Jacobi of the matrix
      const VectorType *diagonal_inverse =
        use_block_jacobi ? nullptr : &data.preconditioner->get_vector();
      const double factor_first = fourth_kind ? 4. / (3. * delta) : 1. / theta;

      // x_new is written into solution_old, then the two are swapped, as in
      // deal.II: solution receives x_new, solution_old keeps x
      if (zero_out_dst)
        {
          if (use_block_jacobi)
            {
              matrix_ptr->apply_block_jacobi(solution, rhs);
              solution *= Number(factor_first);
            }
          else
            chebyshev_first_step<Number>(solution, rhs, *diagonal_inverse, factor_first);
        }
      else
        {
          matrix_ptr->vmult_chebyshev_update(
            solution_old, solution, rhs, diagonal_inverse, Number(0.), Number(factor_first), false);
          solution.swap(solution_old);
        }

      if (data.degree < 2 || std::abs(delta) < 1e-40)
        return;

      double rhok = delta / theta, sigma = theta / delta;
      for (unsigned int k = 0; k < data.degree - 1; ++k)
        {
          double factor1 = 0.0;
          double factor2 = 0.0;
          if (fourth_kind)
            {
              factor1 = (2 * k + 1.) / (2 * k + 5.);
              factor2 = (8 * k + 12.) / (delta * (2 * k + 5.));
            }
          else
            {
              const double rhokp = 1. / (2. * sigma - rhok);
              factor1            = rhokp * rhok;
              factor2            = 2. * rhokp / delta;
              rhok               = rhokp;
            }

          // iteration index k + 1 (vmult) or k + 2 (step) in deal.II: x_old
          // is read from index 2 on
          const bool use_old = k + (zero_out_dst ? 1 : 2) >= 2;
          matrix_ptr->vmult_chebyshev_update(solution_old,
                                             solution,
                                             rhs,
                                             diagonal_inverse,
                                             Number(factor1),
                                             Number(factor2),
                                             use_old);
          solution.swap(solution_old);
        }
    }

    // deal.II's estimate (PreconditionChebyshev::estimate_eigenvalues()) and
    // its theta and delta
    void
    estimate_eigenvalues(const VectorType &rhs) const
    {
      const auto info = use_block_jacobi ? chebyshev_block.estimate_eigenvalues(rhs) :
                                           chebyshev.estimate_eigenvalues(rhs);

      const double alpha = data.smoothing_range > 1. ?
                             info.max_eigenvalue_estimate / data.smoothing_range :
                             std::min(0.9 * info.max_eigenvalue_estimate,
                                      info.min_eigenvalue_estimate);
      delta = data.polynomial_type == AdditionalData::PolynomialType::fourth_kind ?
                info.max_eigenvalue_estimate :
                (info.max_eigenvalue_estimate - alpha) * 0.5;
      theta = (info.max_eigenvalue_estimate + alpha) * 0.5;

      solution_old.reinit(rhs, true);
      eigenvalues_are_initialized = true;
    }

    BaseType          chebyshev;
    BlockType         chebyshev_block;
    const MatrixType *matrix_ptr = nullptr;
    AdditionalData    data;
    bool              fused            = false;
    bool              use_block_jacobi = false;

    mutable bool       eigenvalues_are_initialized = false;
    mutable double     theta                       = 1.;
    mutable double     delta                       = 1.;
    mutable VectorType solution_old;
  };
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
