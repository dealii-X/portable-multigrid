// Transfer between FESystem(FE_SimplexP(p_coarse), 3) and
// FESystem(FE_SimplexP(p_fine), 3) on the same tetrahedra: the dense
// n_fine x n_coarse matrix of an element, one thread per (cell, component).
// Every DoF has one writer, a slot of a locally owned cell of its owner:
// prolongate_and_add() and interpolate() write through it only, without
// weights, atomic adds or an exchange of the written vector.

#ifndef portable_tet_polynomial_transfer_h
#define portable_tet_polynomial_transfer_h

#include <deal.II/base/partitioner.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <vector>

#include "base/portable_mg_transfer_base.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // The constraints may fix DoFs (Dirichlet): prolongate_and_add() and
  // restrict_and_add() take the constrained DoFs as zero and do not write
  // them, interpolate() treats them as any other DoF. Periodic slaves are
  // replaced by the masters of the operators: in src they are not read.
  template <int p_coarse, int p_fine, typename number>
  class TetPolynomialTransfer : public MGTransferBase<3, number>
  {
  public:
    static constexpr int          dim      = 3;
    static constexpr unsigned int n_coarse = (p_coarse + 1) * (p_coarse + 2) * (p_coarse + 3) / 6;
    static constexpr unsigned int n_fine   = (p_fine + 1) * (p_fine + 2) * (p_fine + 3) / 6;

    // an entry of the DoF indices: the local index and two flags
    static constexpr unsigned int constrained = 1u << 31;
    static constexpr unsigned int not_writer  = 1u << 30;
    static constexpr unsigned int index_mask  = not_writer - 1;

    using VectorType = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;

    using MGTransferBase<3, number>::reinit;

    void
    reinit(const OperatorInfoBase<dim>     &op_coarse,
           const OperatorInfoBase<dim>     &op_fine,
           const AffineConstraints<number> &constraints_coarse,
           const AffineConstraints<number> &constraints_fine) override;

    void
    prolongate_and_add(VectorType &dst, const VectorType &src) const override;

    // the transpose of the prolongation
    void
    restrict_and_add(VectorType &dst, const VectorType &src) const override;

    void
    interpolate(VectorType &dst, const VectorType &src) const override;

  private:
    using DeviceSpace = MemorySpace::Default::kokkos_space;

    std::size_t n_cells = 0;

    // [(3 cell + c) n + i]
    Kokkos::View<unsigned int *, DeviceSpace> dofs_coarse, dofs_fine;
    // [i n_coarse + j]: coarse shape function j at fine node i
    Kokkos::View<number *, DeviceSpace> prolongation;
    // [j n_fine + i]: fine shape function i at coarse node j
    Kokkos::View<number *, DeviceSpace> interpolation;
  };



  namespace internal
  {
    // [(3 cell + c) n + i] for the cells in the order of cells_fine, as
    // TetPolynomialTransfer::dofs_coarse
    template <int dim, typename number>
    Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>
    tet_transfer_dof_indices(
      const OperatorInfoBase<dim>                                       &op,
      const std::vector<typename DoFHandler<dim>::active_cell_iterator> &cells_fine,
      const AffineConstraints<number>                                   &constraints,
      const unsigned int                                                 degree,
      const unsigned int                                                 constrained,
      const unsigned int                                                 not_writer)
    {
      const DoFHandler<dim>    &dof_handler = op.get_dof_handler();
      const FiniteElement<dim> &fe          = dof_handler.get_fe();
      AssertThrow(fe.n_components() == dim && fe.n_base_elements() == 1 &&
                    dynamic_cast<const FE_SimplexP<dim> *>(&fe.base_element(0)) != nullptr &&
                    fe.base_element(0).degree == degree,
                  ExcMessage("TetPolynomialTransfer needs FESystem(FE_SimplexP(degree), 3)"));
      const unsigned int n = fe.base_element(0).n_dofs_per_cell();

      const auto                   &partitioner = op.get_vector_partitioner();
      const types::global_dof_index n_owned =
        partitioner ? partitioner->locally_owned_size() : dof_handler.n_dofs();
      AssertThrow((partitioner ? n_owned + partitioner->n_ghost_indices() : n_owned) < not_writer,
                  ExcMessage("TetPolynomialTransfer: local DoF indices need 30 bits"));

      Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> dofs(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "TetPolynomialTransfer dofs"),
        cells_fine.size() * dim * n);
      const auto host = Kokkos::create_mirror_view(dofs);

      std::vector<bool>                    has_writer(n_owned, false);
      std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
      for (std::size_t cell = 0; cell < cells_fine.size(); ++cell)
        {
          AssertThrow(cells_fine[cell]->reference_cell() == ReferenceCells::Tetrahedron,
                      ExcNotImplemented());
          cells_fine[cell]->as_dof_handler_iterator(dof_handler)->get_dof_indices(indices);
          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int i = 0; i < n; ++i)
              {
                const types::global_dof_index index =
                  op.get_periodic_master(indices[fe.component_to_system_index(c, i)]);
                unsigned int entry = partitioner ? partitioner->global_to_local(index) : index;
                if (entry < n_owned && !has_writer[entry])
                  has_writer[entry] = true;
                else
                  entry |= not_writer;
                if (constraints.is_constrained(index))
                  {
                    const auto *entries = constraints.get_constraint_entries(index);
                    AssertThrow(entries == nullptr || entries->empty(),
                                ExcMessage("TetPolynomialTransfer: only constraints fixing a DoF"));
                    entry |= constrained;
                  }
                host((dim * cell + c) * n + i) = entry;
              }
        }
      const auto is_periodic_slave = [&](const types::global_dof_index i)
      {
        const types::global_dof_index global = partitioner ? partitioner->local_to_global(i) : i;
        return op.get_periodic_master(global) != global;
      };
      for (types::global_dof_index i = 0; i < n_owned; ++i)
        AssertThrow(has_writer[i] || is_periodic_slave(i),
                    ExcMessage("TetPolynomialTransfer: a locally owned DoF without a locally "
                               "owned cell"));
      Kokkos::deep_copy(dofs, host);
      return dofs;
    }



    // [row n_columns + column]; exact 0 and 1 where the nodes coincide
    template <typename number>
    Kokkos::View<number *, MemorySpace::Default::kokkos_space>
    tet_transfer_matrix(const FullMatrix<double> &full)
    {
      Kokkos::View<number *, MemorySpace::Default::kokkos_space> matrix(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "TetPolynomialTransfer matrix"),
        full.m() * full.n());
      const auto host = Kokkos::create_mirror_view(matrix);
      for (unsigned int row = 0; row < full.m(); ++row)
        for (unsigned int column = 0; column < full.n(); ++column)
          {
            double value = full(row, column);
            if (std::abs(value) < 1e-14)
              value = 0.;
            else if (std::abs(value - 1.) < 1e-14)
              value = 1.;
            host(row * full.n() + column) = value;
          }
      Kokkos::deep_copy(matrix, host);
      return matrix;
    }
  } // namespace internal



  template <int p_coarse, int p_fine, typename number>
  void
  TetPolynomialTransfer<p_coarse, p_fine, number>::reinit(
    const OperatorInfoBase<dim>     &op_coarse,
    const OperatorInfoBase<dim>     &op_fine,
    const AffineConstraints<number> &constraints_coarse,
    const AffineConstraints<number> &constraints_fine)
  {
    AssertThrow(&op_coarse.get_dof_handler().get_triangulation() ==
                  &op_fine.get_dof_handler().get_triangulation(),
                ExcMessage("TetPolynomialTransfer: the levels need the same triangulation"));

    std::vector<typename DoFHandler<dim>::active_cell_iterator> cells;
    for (const auto &color : op_fine.get_colored_graph())
      cells.insert(cells.end(), color.begin(), color.end());
    n_cells = cells.size();

    dofs_coarse = internal::tet_transfer_dof_indices(
      op_coarse, cells, constraints_coarse, p_coarse, constrained, not_writer);
    dofs_fine = internal::tet_transfer_dof_indices(
      op_fine, cells, constraints_fine, p_fine, constrained, not_writer);

    const FiniteElement<dim> &fe_coarse = op_coarse.get_dof_handler().get_fe().base_element(0);
    const FiniteElement<dim> &fe_fine   = op_fine.get_dof_handler().get_fe().base_element(0);
    FullMatrix<double>        matrix(n_fine, n_coarse);
    FETools::get_projection_matrix(fe_coarse, fe_fine, matrix);
    prolongation = internal::tet_transfer_matrix<number>(matrix);
    matrix.reinit(n_coarse, n_fine);
    FETools::get_interpolation_matrix(fe_fine, fe_coarse, matrix);
    interpolation = internal::tet_transfer_matrix<number>(matrix);
  }



  template <int p_coarse, int p_fine, typename number>
  void
  TetPolynomialTransfer<p_coarse, p_fine, number>::prolongate_and_add(VectorType       &dst,
                                                                      const VectorType &src) const
  {
    const bool src_has_ghosts = src.has_ghost_elements();
    if (!src_has_ghosts)
      src.update_ghost_values();

    const auto          coarse = dofs_coarse;
    const auto          fine   = dofs_fine;
    const auto          matrix = prolongation;
    const number *const u      = src.get_values();
    number *const       v      = dst.get_values();
    Kokkos::parallel_for(
      "TetPolynomialTransfer prolongate",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_cells * dim),
      KOKKOS_LAMBDA(const std::size_t t) {
        number values[n_coarse];
        for (unsigned int j = 0; j < n_coarse; ++j)
          {
            const unsigned int dof = coarse(t * n_coarse + j);
            values[j]              = (dof & constrained) ? number(0) : u[dof & index_mask];
          }
        for (unsigned int i = 0; i < n_fine; ++i)
          {
            const unsigned int dof = fine(t * n_fine + i);
            if ((dof & (constrained | not_writer)) == 0)
              {
                number sum = 0;
                for (unsigned int j = 0; j < n_coarse; ++j)
                  sum += matrix(i * n_coarse + j) * values[j];
                v[dof] += sum;
              }
          }
      });
    Kokkos::fence();

    if (!src_has_ghosts)
      src.zero_out_ghost_values();
  }



  template <int p_coarse, int p_fine, typename number>
  void
  TetPolynomialTransfer<p_coarse, p_fine, number>::restrict_and_add(VectorType       &dst,
                                                                    const VectorType &src) const
  {
    dst.zero_out_ghost_values();

    const auto          coarse = dofs_coarse;
    const auto          fine   = dofs_fine;
    const auto          matrix = prolongation;
    const number *const u      = src.get_values();
    number *const       v      = dst.get_values();
    Kokkos::parallel_for(
      "TetPolynomialTransfer restrict",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_cells * dim),
      KOKKOS_LAMBDA(const std::size_t t) {
        // every fine DoF once: through its writer
        number values[n_fine];
        for (unsigned int i = 0; i < n_fine; ++i)
          {
            const unsigned int dof = fine(t * n_fine + i);
            values[i]              = (dof & (constrained | not_writer)) ? number(0) : u[dof];
          }
        for (unsigned int j = 0; j < n_coarse; ++j)
          {
            const unsigned int dof = coarse(t * n_coarse + j);
            if ((dof & constrained) == 0)
              {
                number sum = 0;
                for (unsigned int i = 0; i < n_fine; ++i)
                  sum += matrix(i * n_coarse + j) * values[i];
                Kokkos::atomic_add(&v[dof & index_mask], sum);
              }
          }
      });
    Kokkos::fence();

    dst.compress(VectorOperation::add);
  }



  template <int p_coarse, int p_fine, typename number>
  void
  TetPolynomialTransfer<p_coarse, p_fine, number>::interpolate(VectorType       &dst,
                                                               const VectorType &src) const
  {
    const bool src_has_ghosts = src.has_ghost_elements();
    if (!src_has_ghosts)
      src.update_ghost_values();

    const auto          coarse = dofs_coarse;
    const auto          fine   = dofs_fine;
    const auto          matrix = interpolation;
    const number *const u      = src.get_values();
    number *const       v      = dst.get_values();
    Kokkos::parallel_for(
      "TetPolynomialTransfer interpolate",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_cells * dim),
      KOKKOS_LAMBDA(const std::size_t t) {
        number values[n_fine];
        for (unsigned int i = 0; i < n_fine; ++i)
          values[i] = u[fine(t * n_fine + i) & index_mask];
        for (unsigned int j = 0; j < n_coarse; ++j)
          {
            const unsigned int dof = coarse(t * n_coarse + j);
            if ((dof & not_writer) == 0)
              {
                number sum = 0;
                for (unsigned int i = 0; i < n_fine; ++i)
                  sum += matrix(j * n_fine + i) * values[i];
                v[dof & index_mask] = sum;
              }
          }
      });
    Kokkos::fence();

    if (!src_has_ghosts)
      src.zero_out_ghost_values();
  }

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
