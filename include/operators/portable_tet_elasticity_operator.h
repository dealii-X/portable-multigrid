// (grad v, material.stress(grad u)) for FESystem(FE_SimplexP(fe_degree), 3)
// on straight tetrahedra, with the kernels of
// kernels/elasticity_tet_element_kernel.h on the vectors of the DoFHandler.
// No Portable::MatrixFree: the DoF indices and the geometry of the locally
// owned cells are set up here.

#ifndef portable_tet_elasticity_operator_h
#define portable_tet_elasticity_operator_h

#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#include <memory>
#include <vector>

#include "kernels/elasticity_tet_element_kernel.h"
#include "operators/portable_elasticity_operator.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace internal
  {
    // Access of the kernels for tetrahedra to a vector with ghost entries:
    // dof_indices[(3 cell + c) nm + i] is the local index of shape function
    // i of component c, constrained DoFs (invalid_unsigned_int) read as zero
    // and are not written.
    template <typename number, unsigned int nm>
    struct TetGlobalAccess
    {
      Kokkos::View<const unsigned int *, MemorySpace::Default::kokkos_space> dof_indices;
      const number                                                          *src;
      number                                                                *dst;
      // linearized kernels: the state
      const number *state = nullptr;

      KOKKOS_INLINE_FUNCTION number
      read(const unsigned int c, const std::size_t cell, const unsigned int i) const
      {
        const unsigned int dof = dof_indices((3 * cell + c) * nm + i);
        return (dof == numbers::invalid_unsigned_int) ? number(0) : src[dof];
      }

      KOKKOS_INLINE_FUNCTION void
      write(const unsigned int c,
            const std::size_t  cell,
            const unsigned int i,
            const number       value) const
      {
        const unsigned int dof = dof_indices((3 * cell + c) * nm + i);
        if (dof != numbers::invalid_unsigned_int)
          Kokkos::atomic_add(&dst[dof], value);
      }

      KOKKOS_INLINE_FUNCTION number
      read_state(const unsigned int c, const std::size_t cell, const unsigned int i) const
      {
        const unsigned int dof = dof_indices((3 * cell + c) * nm + i);
        return (dof == numbers::invalid_unsigned_int) ? number(0) : state[dof];
      }
    };



    // Material::linearized_stress(grad_u, grad_du) on the arrays of the
    // kernels for tetrahedra
    template <typename number, typename Material>
    struct TetLinearizedStress
    {
      Material material;

      DEAL_II_HOST_DEVICE void
      operator()(const number (&grad_state)[3][3],
                 const number (&grad)[3][3],
                 number (&P)[3][3]) const
      {
        Tensor<2, 3, number> grad_u, grad_du;
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            {
              grad_u[i][j]  = grad_state[i][j];
              grad_du[i][j] = grad[i][j];
            }
        const Tensor<2, 3, number> stress = material.linearized_stress(grad_u, grad_du);
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            P[i][j] = stress[i][j];
      }
    };
  } // namespace internal



  // one thread per element up to degree 2, the packed batches for degree 3
  template <int fe_degree>
  constexpr Benchmark::TetLayout default_tet_layout =
    (fe_degree <= 2) ? Benchmark::TetLayout::element : Benchmark::TetLayout::packed;



  // the size of QGaussSimplex<3>(fe_degree + 1), the quadrature of ExaDG:
  // 6, 14, 35 points for degree 1, 2, 3
  template <int fe_degree>
  constexpr unsigned int default_tet_n_q_points = (fe_degree == 1) ? 6u :
                                                  (fe_degree == 2) ? 14u :
                                                                     35u;



  // n_q_points: the size of the quadrature formula, by default
  // QGaussSimplex(fe_degree + 1).
  // The constraints may only fix DoFs (Dirichlet); the operator is the
  // identity on them and takes them as zero in u.
  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points = default_tet_n_q_points<fe_degree>,
            Benchmark::TetLayout layout     = default_tet_layout<fe_degree>>
  class TetElasticityOperator
  {
  public:
    static constexpr int          dim = 3;
    static constexpr unsigned int n_shape_functions =
      (fe_degree + 1) * (fe_degree + 2) * (fe_degree + 3) / 6;

    using VectorType = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;
    using Stress     = internal::BenchmarkStress<number, Material>;
    using Kernel =
      Benchmark::TetKernel<layout, number, n_shape_functions, n_q_points, Stress, true>;
    using LinearizedStress = internal::TetLinearizedStress<number, Material>;
    using LinearizedKernel = Benchmark::
      TetKernel<layout, number, n_shape_functions, n_q_points, LinearizedStress, true, true>;

    TetElasticityOperator(const DoFHandler<dim>           &dof_handler,
                          const AffineConstraints<number> &constraints,
                          const Quadrature<dim>           &quadrature,
                          const Material                  &material);

    // with QGaussSimplex(fe_degree + 1)
    TetElasticityOperator(const DoFHandler<dim>           &dof_handler,
                          const AffineConstraints<number> &constraints,
                          const Material                  &material)
      : TetElasticityOperator(dof_handler, constraints, QGaussSimplex<dim>(fe_degree + 1), material)
    {}

    void
    initialize_dof_vector(VectorType &vec) const;

    // dst = (grad v, material.stress(grad u)), dst = u on the constrained DoFs
    void
    vmult(VectorType &dst, const VectorType &u) const;

    // R(u) = vmult(); nothing is stored for the linearized operator
    void
    evaluate_residual(VectorType &residual, const VectorType &u) const
    {
      vmult(residual, u);
    }

    // the operator linearized at u: dst = (grad v, P'(grad u) grad src),
    // grad u recomputed from u, dst = src on the constrained DoFs
    void
    vmult_linearized(VectorType &dst, const VectorType &src, const VectorType &u) const;

    // dst = src on the constrained DoFs (public for nvcc: it has a kernel)
    void
    copy_constrained_values(VectorType &dst, const VectorType &src) const;

    std::size_t
    n_cells() const
    {
      return n_owned_cells;
    }

    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const
    {
      return partitioner;
    }

  private:
    using DeviceSpace = MemorySpace::Default::kokkos_space;

    std::size_t                                        n_owned_cells;
    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;

    // [(3 cell + c) nm + i]
    Kokkos::View<unsigned int *, DeviceSpace> dof_indices;
    // local indices of the constrained locally owned DoFs
    Kokkos::View<unsigned int *, DeviceSpace> constrained_dofs;
    // [cell][10]: det J, then d xi_d / d x_e
    Kokkos::View<number *, DeviceSpace> geometry;

    std::unique_ptr<Kernel>           kernel;
    std::unique_ptr<LinearizedKernel> linearized_kernel;
  };



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::TetElasticityOperator(
    const DoFHandler<dim>           &dof_handler,
    const AffineConstraints<number> &constraints,
    const Quadrature<dim>           &quadrature,
    const Material                  &material)
  {
    constexpr unsigned int nm = n_shape_functions;

    const FiniteElement<dim> &fe = dof_handler.get_fe();
    AssertThrow(fe.n_components() == dim && fe.n_base_elements() == 1 &&
                  dynamic_cast<const FE_SimplexP<dim> *>(&fe.base_element(0)) != nullptr &&
                  fe.base_element(0).degree == fe_degree,
                ExcMessage("TetElasticityOperator needs FESystem(FE_SimplexP(fe_degree), 3)"));
    AssertThrow(quadrature.size() == n_q_points,
                ExcDimensionMismatch(quadrature.size(), n_q_points));
    const FiniteElement<dim> &fe_scalar = fe.base_element(0);

    const MPI_Comm comm          = dof_handler.get_mpi_communicator();
    const IndexSet locally_owned = dof_handler.locally_owned_dofs();

    // the DoFs of the locally owned cells
    std::vector<std::vector<types::global_dof_index>> cell_dofs;
    std::vector<number>                               host_geometry;
    std::vector<types::global_dof_index>              indices(fe.n_dofs_per_cell());
    std::vector<types::global_dof_index>              ghost_indices;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          AssertThrow(cell->reference_cell() == ReferenceCells::Tetrahedron, ExcNotImplemented());
          cell->get_dof_indices(indices);
          cell_dofs.push_back(indices);
          for (const auto index : indices)
            if (!locally_owned.is_element(index))
              ghost_indices.push_back(index);

          // x = v_0 + jacobian xi
          Tensor<2, dim> jacobian;
          for (unsigned int d = 0; d < dim; ++d)
            for (unsigned int x = 0; x < dim; ++x)
              jacobian[x][d] = cell->vertex(d + 1)[x] - cell->vertex(0)[x];
          const Tensor<2, dim> inverse = invert(jacobian);
          host_geometry.push_back(determinant(jacobian));
          for (unsigned int d = 0; d < dim; ++d)
            for (unsigned int x = 0; x < dim; ++x)
              host_geometry.push_back(inverse[d][x]);
        }
    n_owned_cells = cell_dofs.size();

    std::sort(ghost_indices.begin(), ghost_indices.end());
    ghost_indices.erase(std::unique(ghost_indices.begin(), ghost_indices.end()),
                        ghost_indices.end());
    IndexSet ghosts(dof_handler.n_dofs());
    ghosts.add_indices(ghost_indices.begin(), ghost_indices.end());
    partitioner = std::make_shared<Utilities::MPI::Partitioner>(locally_owned, ghosts, comm);

    const auto is_constrained = [&](const types::global_dof_index index)
    {
      if (!constraints.is_constrained(index))
        return false;
      const auto *entries = constraints.get_constraint_entries(index);
      AssertThrow(entries == nullptr || entries->empty(),
                  ExcMessage("TetElasticityOperator: only constraints fixing a DoF"));
      return true;
    };

    dof_indices = Kokkos::View<unsigned int *, DeviceSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "TetElasticityOperator dof_indices"),
      n_owned_cells * dim * nm);
    {
      const auto host = Kokkos::create_mirror_view(dof_indices);
      for (std::size_t cell = 0; cell < n_owned_cells; ++cell)
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int i = 0; i < nm; ++i)
            {
              const types::global_dof_index index =
                cell_dofs[cell][fe.component_to_system_index(c, i)];
              host((dim * cell + c) * nm + i) = is_constrained(index) ?
                                                  numbers::invalid_unsigned_int :
                                                  partitioner->global_to_local(index);
            }
      Kokkos::deep_copy(dof_indices, host);
    }

    {
      std::vector<unsigned int> constrained;
      for (const auto index : locally_owned)
        if (is_constrained(index))
          constrained.push_back(partitioner->global_to_local(index));
      constrained_dofs = Kokkos::View<unsigned int *, DeviceSpace>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "TetElasticityOperator constrained_dofs"),
        constrained.size());
      const auto host = Kokkos::create_mirror_view(constrained_dofs);
      for (std::size_t i = 0; i < constrained.size(); ++i)
        host(i) = constrained[i];
      Kokkos::deep_copy(constrained_dofs, host);
    }

    geometry =
      Kokkos::View<number *, DeviceSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                                             "TetElasticityOperator geometry"),
                                          host_geometry.size());
    {
      const auto host = Kokkos::create_mirror_view(geometry);
      for (std::size_t i = 0; i < host_geometry.size(); ++i)
        host(i) = host_geometry[i];
      Kokkos::deep_copy(geometry, host);
    }

    // [i][q], derivatives on the reference cell
    std::vector<number> dbasis[dim];
    for (unsigned int d = 0; d < dim; ++d)
      {
        dbasis[d].resize(nm * n_q_points);
        for (unsigned int i = 0; i < nm; ++i)
          for (unsigned int q = 0; q < n_q_points; ++q)
            dbasis[d][i * n_q_points + q] = fe_scalar.shape_grad(i, quadrature.point(q))[d];
      }
    const std::vector<number> weights(quadrature.get_weights().begin(),
                                      quadrature.get_weights().end());
    kernel = std::make_unique<Kernel>(
      n_owned_cells, dbasis[0], dbasis[1], dbasis[2], Stress{material}, weights);
    linearized_kernel = std::make_unique<LinearizedKernel>(
      n_owned_cells, dbasis[0], dbasis[1], dbasis[2], LinearizedStress{material}, weights);
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::initialize_dof_vector(
    VectorType &vec) const
  {
    vec.reinit(partitioner);
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::vmult(
    VectorType       &dst,
    const VectorType &u) const
  {
    dst = 0.;
    u.update_ghost_values();

    if (n_owned_cells > 0)
      kernel->apply(geometry,
                    internal::TetGlobalAccess<number, n_shape_functions>{dof_indices,
                                                                         u.get_values(),
                                                                         dst.get_values()},
                    kernel->default_n_teams());
    Kokkos::fence();

    dst.compress(VectorOperation::add);
    u.zero_out_ghost_values();

    copy_constrained_values(dst, u);
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::vmult_linearized(
    VectorType       &dst,
    const VectorType &src,
    const VectorType &u) const
  {
    dst = 0.;
    src.update_ghost_values();
    const bool u_has_ghosts = u.has_ghost_elements();
    if (!u_has_ghosts)
      u.update_ghost_values();

    if (n_owned_cells > 0)
      linearized_kernel->apply(geometry,
                               internal::TetGlobalAccess<number, n_shape_functions>{
                                 dof_indices, src.get_values(), dst.get_values(), u.get_values()},
                               linearized_kernel->default_n_teams());
    Kokkos::fence();

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();
    if (!u_has_ghosts)
      u.zero_out_ghost_values();

    copy_constrained_values(dst, src);
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::copy_constrained_values(
    VectorType       &dst,
    const VectorType &src) const
  {
    const auto    constrained = constrained_dofs;
    const number *src_values  = src.get_values();
    number       *dst_values  = dst.get_values();
    Kokkos::parallel_for(
      "TetElasticityOperator constrained DoFs",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, constrained.extent(0)),
      KOKKOS_LAMBDA(const unsigned int i) {
        dst_values[constrained(i)] = src_values[constrained(i)];
      });
  }
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
