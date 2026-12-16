#ifndef portable_tet_elasticity_tangent_level_operator_h
#define portable_tet_elasticity_tangent_level_operator_h

#include <deal.II/base/index_set.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <memory>

#include "base/portable_laplace_operator_base.h"
#include "operators/portable_tet_elasticity_operator.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // The operator of TetElasticityOperator linearized at the u of the last
  // linearize() call, as a multigrid level operator: the interface of
  // ElasticityTangentLevelOperator. It keeps a reference to u, which has to
  // stay alive and unchanged while the operator is in use. The prescribed
  // DoFs are those of TetElasticityOperator: no mask vectors.
  template <int fe_degree, typename number, typename Material>
  class TetElasticityTangentLevelOperator
    : public LaplaceOperatorBase<3,
                                 LinearAlgebra::distributed::Vector<number, MemorySpace::Default>>
  {
  public:
    static constexpr int dim = 3;

    using VectorType   = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;
    using Operator     = TetElasticityOperator<fe_degree, number, Material>;
    using ColoredGraph = typename OperatorInfoBase<dim>::ColoredGraph;

    // prescribed: the DoFs of the locally owned cells with values set by the
    // caller
    TetElasticityTangentLevelOperator(const DoFHandler<dim>           &dof_handler,
                                      const AffineConstraints<number> &constraints,
                                      const Material                  &material,
                                      const IndexSet                  &prescribed)
      : op(dof_handler, constraints, material, prescribed)
    {}

    // stores the linearization data and keeps a reference to u; residual is
    // R(u)
    void
    linearize(VectorType &residual, const VectorType &u)
    {
      op.evaluate_residual_and_linearize(residual, u);
      linearization_point = &u;
    }

    void
    linearize(const VectorType &u)
    {
      if (tmp.size() == 0)
        op.initialize_dof_vector(tmp);
      linearize(tmp, u);
    }

    // linearized at u with the data stored by other, a TetElasticityOperator
    // of another number type on the same mesh: shared, not recomputed
    template <typename OtherOperator>
    void
    linearize_shared(const VectorType &u, const OtherOperator &other)
    {
      op.set_linearization_values(other.get_linearization_values());
      linearization_point = &u;
    }

    // TetElasticityOperator::set_macroscopic_gradient(), before linearize()
    void
    set_macroscopic_gradient(const Tensor<2, dim> &H)
    {
      op.set_macroscopic_gradient(H);
    }

    Operator &
    get_operator()
    {
      return op;
    }

    void
    vmult(VectorType &dst, const VectorType &src) const override
    {
      Assert(linearization_point != nullptr, ExcMessage("vmult() needs linearize() first"));
      op.vmult_linearized(dst, src, *linearization_point);
    }

    void
    vmult_dummy(VectorType &dst, const VectorType &src, const bool, const bool) const override
    {
      vmult(dst, src);
    }

    void
    Tvmult(VectorType &dst, const VectorType &src) const override
    {
      vmult(dst, src);
    }

    void
    initialize_dof_vector(VectorType &vec) const override
    {
      op.initialize_dof_vector(vec);
    }

    void
    compute_diagonal() override;

    std::shared_ptr<DiagonalMatrix<VectorType>>
    get_matrix_diagonal_inverse() const override
    {
      return inverse_diagonal_entries;
    }

    types::global_dof_index
    m() const override
    {
      return op.get_dof_handler().n_dofs();
    }

    types::global_dof_index
    n() const override
    {
      return op.get_dof_handler().n_dofs();
    }

    number
    el(const types::global_dof_index, const types::global_dof_index) const override
    {
      AssertThrow(false, ExcNotImplemented());
      return 0.;
    }

    const DoFHandler<dim> &
    get_dof_handler() const override
    {
      return op.get_dof_handler();
    }

    const ColoredGraph &
    get_colored_graph() const override
    {
      return op.get_colored_graph();
    }

    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const override
    {
      return op.get_vector_partitioner();
    }

    bool
    use_overlap_communication_computation() const override
    {
      return op.use_overlap_communication_computation();
    }

    types::global_dof_index
    get_periodic_master(const types::global_dof_index dof) const override
    {
      return op.get_periodic_master(dof);
    }

  private:
    Operator          op;
    const VectorType *linearization_point = nullptr;
    VectorType        tmp;

    std::shared_ptr<DiagonalMatrix<VectorType>> inverse_diagonal_entries;
  };



  template <int fe_degree, typename number, typename Material>
  void
  TetElasticityTangentLevelOperator<fe_degree, number, Material>::compute_diagonal()
  {
    Assert(linearization_point != nullptr,
           ExcMessage("compute_diagonal() needs linearize() first"));
    inverse_diagonal_entries = std::make_shared<DiagonalMatrix<VectorType>>();
    VectorType &diagonal     = inverse_diagonal_entries->get_vector();
    op.compute_linearized_diagonal(diagonal, *linearization_point);

    number *raw_diagonal = diagonal.get_values();
    Kokkos::parallel_for(
      "TetElasticityTangentLevelOperator invert diagonal",
      Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(
        0, diagonal.locally_owned_size()),
      KOKKOS_LAMBDA(const int i) { raw_diagonal[i] = 1. / raw_diagonal[i]; });
    Kokkos::fence();
  }
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
