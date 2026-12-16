// (grad v, material.stress(grad u)) for FESystem(FE_SimplexP(fe_degree), 3)
// on straight tetrahedra, with the kernels of
// kernels/elasticity_tet_element_kernel.h on the vectors of the DoFHandler.
// No Portable::MatrixFree: the DoF indices and the geometry of the locally
// owned cells are set up here.

#ifndef portable_tet_elasticity_operator_h
#define portable_tet_elasticity_operator_h

#include <deal.II/base/index_set.h>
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

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/portable_operator_info_base.h"
#include "kernels/elasticity_tet_element_kernel.h"
#include "operators/portable_elasticity_operator.h"

// after the operator: needs its FEEvaluation
#include "kernels/portable_elasticity_diagonal_kernel.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace internal
  {
    // flags of an entry of the DoF indices, above the local index
    constexpr unsigned int tet_constrained_dof = 1u << 31;
    constexpr unsigned int tet_prescribed_dof  = 1u << 30;
    constexpr unsigned int tet_dof_index_mask  = tet_prescribed_dof - 1;



    // Access of the kernels for tetrahedra to a vector with ghost entries:
    // dof_indices[(3 cell + c) nm + i] is the local index of shape function
    // i of component c with its flags. Constrained DoFs read as zero,
    // constrained and prescribed DoFs are not written; src_zero: the flags
    // of the DoFs that read as zero in src.
    template <typename number, unsigned int nm>
    struct TetGlobalAccess
    {
      Kokkos::View<const unsigned int *, MemorySpace::Default::kokkos_space> dof_indices;
      const number                                                          *src;
      number                                                                *dst;
      // linearized kernels: the state
      const number *state    = nullptr;
      unsigned int  src_zero = tet_constrained_dof;

      KOKKOS_INLINE_FUNCTION number
      read(const unsigned int c, const std::size_t cell, const unsigned int i) const
      {
        const unsigned int dof = dof_indices((3 * cell + c) * nm + i);
        return (dof & src_zero) ? number(0) : src[dof & tet_dof_index_mask];
      }

      KOKKOS_INLINE_FUNCTION void
      write(const unsigned int c,
            const std::size_t  cell,
            const unsigned int i,
            const number       value) const
      {
        const unsigned int dof = dof_indices((3 * cell + c) * nm + i);
        if ((dof & (tet_constrained_dof | tet_prescribed_dof)) == 0)
          Kokkos::atomic_add(&dst[dof], value);
      }

      KOKKOS_INLINE_FUNCTION number
      read_state(const unsigned int c, const std::size_t cell, const unsigned int i) const
      {
        const unsigned int dof = dof_indices((3 * cell + c) * nm + i);
        return (dof & tet_constrained_dof) ? number(0) : state[dof & tet_dof_index_mask];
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



    // The stress with the data of MaterialLinearization per quadrature
    // point, numbered by the kernel (point_index()). linearize = false: the
    // stress at grad, storing the data; true: the stress linearized at the
    // stored data in the direction grad.
    template <typename number, typename Material, bool linearize>
    struct TetPointStress
    {
      using Linearization = MaterialLinearization<3, number, Material>;
      using StoredData    = QuadraturePointData<number, typename Linearization::Data>;

      Material   material;
      StoredData stored;

      DEAL_II_HOST_DEVICE void
      operator()(const std::size_t point, const number (&grad)[3][3], number (&P)[3][3]) const
      {
        Tensor<2, 3, number> g;
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            g[i][j] = grad[i][j];

        Tensor<2, 3, number> stress;
        if constexpr (linearize)
          {
            stress = Linearization::linearized_stress(material, stored.get(point), g);
          }
        else
          {
            typename Linearization::Data data;
            stress = Linearization::stress(material, g, data);
            stored.set(point, data);
          }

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
  // The linearized operator as ElasticityOperator: Material selects through
  // MaterialLinearization what evaluate_residual_and_linearize() stores per
  // quadrature point, nothing with RecomputedLinearization (level 0).
  // The constraints may fix DoFs (Dirichlet): the operator is the identity on
  // them and takes them as zero in u. Or periodicity u_s = u_m: P^T A P,
  // dst[s] = src[s], as ElasticityOperator. On several ranks that needs
  // Triangulation::add_periodicity() on the serial triangulation, before the
  // description of the fullydistributed one is created (the cells behind the
  // periodic faces are ghost cells then), and on the latter.
  // Only the constraints on the DoFs of the locally owned cells are used:
  // on a parallel::fullydistributed::Triangulation the outer faces of the
  // ghost cells are boundary faces with boundary id 0, so
  // VectorTools::interpolate_boundary_values() for that id also constrains
  // their DoFs, none of which belongs to a locally owned cell.
  // prescribed: DoFs with values set by the caller, those of the locally
  // owned cells (not constrained). The residual reads them from u and is
  // zero on them; the linearized operator is the identity on them and takes
  // them as zero in src (with their indicator S and D = 1 - S: D A D + S),
  // its diagonal is 1.
  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points = default_tet_n_q_points<fe_degree>,
            Benchmark::TetLayout layout     = default_tet_layout<fe_degree>>
  class TetElasticityOperator : public OperatorInfoBase<3>
  {
  public:
    static constexpr int dim = 3;
    using ColoredGraph       = typename OperatorInfoBase<3>::ColoredGraph;
    static constexpr unsigned int n_shape_functions =
      (fe_degree + 1) * (fe_degree + 2) * (fe_degree + 3) / 6;

    using VectorType = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;
    using Stress     = internal::BenchmarkStress<number, Material>;
    using Kernel =
      Benchmark::TetKernel<layout, number, n_shape_functions, n_q_points, Stress, true>;
    using LinearizedStress = internal::TetLinearizedStress<number, Material>;
    using LinearizedKernel = Benchmark::
      TetKernel<layout, number, n_shape_functions, n_q_points, LinearizedStress, true, true>;
    // with the stored data
    using StoreStress  = internal::TetPointStress<number, Material, false>;
    using StoredStress = internal::TetPointStress<number, Material, true>;
    using StoreKernel =
      Benchmark::TetKernel<layout, number, n_shape_functions, n_q_points, StoreStress, true>;
    using StoredKernel =
      Benchmark::TetKernel<layout, number, n_shape_functions, n_q_points, StoredStress, true>;
    using StoredData = typename StoreStress::StoredData;

    // numbers stored per quadrature point
    static constexpr unsigned int n_linearization_components = StoredData::n_components;

    // level 0: vmult_linearized() recomputes grad u from its argument u
    static constexpr bool linearization_from_solution =
      MaterialLinearization<dim, number, Material>::from_solution;

    TetElasticityOperator(const DoFHandler<dim>           &dof_handler,
                          const AffineConstraints<number> &constraints,
                          const Quadrature<dim>           &quadrature,
                          const Material                  &material,
                          const IndexSet                  &prescribed = IndexSet());

    // with QGaussSimplex(fe_degree + 1)
    TetElasticityOperator(const DoFHandler<dim>           &dof_handler,
                          const AffineConstraints<number> &constraints,
                          const Material                  &material,
                          const IndexSet                  &prescribed = IndexSet())
      : TetElasticityOperator(dof_handler,
                              constraints,
                              QGaussSimplex<dim>(fe_degree + 1),
                              material,
                              prescribed)
    {}

    void
    initialize_dof_vector(VectorType &vec) const;

    // dst = (grad v, material.stress(grad u)), dst = u on the constrained
    // DoFs, 0 on the prescribed ones
    void
    vmult(VectorType &dst, const VectorType &u) const;

    // R(u) = vmult(); stores nothing, the linearization point stays
    void
    evaluate_residual(VectorType &residual, const VectorType &u) const
    {
      vmult(residual, u);
    }

    // R(u), storing the material's linearization data at all quadrature
    // points: u becomes the linearization point of vmult_linearized() and
    // compute_linearized_diagonal()
    void
    evaluate_residual_and_linearize(VectorType &residual, const VectorType &u);

    // the operator linearized at u: dst = (grad v, P'(grad u) grad src),
    // dst = src on the constrained and prescribed DoFs; u is the u of the last
    // evaluate_residual_and_linearize(). The stored levels read their data
    // and not u, level 0 recomputes grad u from u.
    void
    vmult_linearized(VectorType &dst, const VectorType &src, const VectorType &u) const;

    // the diagonal of the operator linearized at u (as vmult_linearized()), 1
    // on the constrained DoFs. One thread per element, or per (element,
    // quadrature point) for data stored in that order; 1 also on the
    // prescribed DoFs. With g_j = J^{-T} e_j and
    // C^c[j][l] = JxW (P'(grad u)(e_c x g_j) g_l)_c at a quadrature point,
    // D_(i,c) = sum_q sum_{j,l} d_j phi_i d_l phi_i C^c[j][l]: 9 evaluations
    // of the tangent per point, as kernels/portable_elasticity_diagonal_kernel.h.
    void
    compute_linearized_diagonal(VectorType &diagonal, const VectorType &u) const;

    // The element matrices of the operator linearized at the data stored by
    // evaluate_residual_and_linearize(), added on the device as
    // ElasticityOperator::add_linearized_matrix(): matrix.add(row, column,
    // value) with the DoF indices of the vectors of this operator; rows and
    // columns of constrained and prescribed DoFs left out. Degree 1 only: the
    // gradients are constant on a cell, so a thread per cell sums
    // A[e][a][c][b] = JxW (P'(e_c x e_b))[e][a] over the points and adds
    // grad phi_i . A grad phi_k. Not at storage level 0.
    template <typename MatrixAccess>
    void
    add_linearized_matrix(const MatrixAccess &matrix) const;

    // the integrals over the domain of P = material.stress(grad u)
    // (row-major, dim * dim numbers), of 1 and of det(F), summed over the
    // ranks, as ElasticityOperator::integrate_stress()
    std::array<double, dim * dim + 2>
    integrate_stress(const VectorType &u) const;

    // the stored linearization data, shared with an operator of another
    // number type on the same mesh (same storage type, quadrature and layout)
    const typename StoredData::ViewType &
    get_linearization_values() const
    {
      return linearization_data.values;
    }

    void
    set_linearization_values(const typename StoredData::ViewType &values);

    // for an AffineGradientMaterial, as ElasticityOperator: H of all later
    // calls, the stored linearization data stay
    void
    set_macroscopic_gradient(const Tensor<2, dim> &H);

    // dst = src on the constrained DoFs, linearized: and on the prescribed
    // ones (public for nvcc: it has a kernel)
    void
    copy_constrained_values(VectorType       &dst,
                            const VectorType &src,
                            const bool        linearized = false) const;

    std::size_t
    n_cells() const
    {
      return n_owned_cells;
    }

    // OperatorInfoBase, for the multigrid transfers
    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const override
    {
      return partitioner;
    }

    const DoFHandler<dim> &
    get_dof_handler() const override
    {
      return *dof_handler;
    }

    // one color: the locally owned cells in the order of the kernels
    const ColoredGraph &
    get_colored_graph() const override
    {
      return colored_graph;
    }

    bool
    use_overlap_communication_computation() const override
    {
      return false;
    }

    types::global_dof_index
    get_periodic_master(const types::global_dof_index dof) const override
    {
      const auto it = periodic_masters.find(dof);
      return it == periodic_masters.end() ? dof : it->second;
    }

  private:
    using DeviceSpace = MemorySpace::Default::kokkos_space;

    ObserverPointer<const DoFHandler<dim>>             dof_handler;
    ColoredGraph                                       colored_graph;
    std::size_t                                        n_owned_cells;
    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;
    std::unordered_map<types::global_dof_index, types::global_dof_index> periodic_masters;

    // [(3 cell + c) nm + i]
    Kokkos::View<unsigned int *, DeviceSpace> dof_indices;
    // local indices of the constrained locally owned DoFs, and with the
    // prescribed ones
    Kokkos::View<unsigned int *, DeviceSpace> constrained_dofs;
    Kokkos::View<unsigned int *, DeviceSpace> fixed_dofs;
    // [cell][10]: det J, then d xi_d / d x_e
    Kokkos::View<number *, DeviceSpace> geometry;

    // for the diagonal: [(d n_q_points + q) nm + i] and the weights
    Kokkos::View<number *, DeviceSpace> shape_gradients;
    Kokkos::View<number *, DeviceSpace> quadrature_weights;
    Material                            material;

    std::unique_ptr<Kernel> kernel;
    // level 0
    std::unique_ptr<LinearizedKernel> linearized_kernel;

    // the data of the last evaluate_residual_and_linearize() and its kernels,
    // set up at the first call (in the constructor if nothing is stored);
    // allocated unless set by set_linearization_values()
    void
    setup_stored_kernels();

    StoredData                    linearization_data;
    std::unique_ptr<StoreKernel>  store_kernel;
    std::unique_ptr<StoredKernel> stored_kernel;

    // [d][i n_q_points + q] and the weights, for the kernels
    std::vector<number> dbasis[dim];
    std::vector<number> weights;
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
    const Material                  &material,
    const IndexSet                  &prescribed)
    : dof_handler(&dof_handler)
    , colored_graph(1)
    , material(material)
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

    periodic_masters = make_periodic_masters(dof_handler, constraints);

    // the DoFs of the locally owned cells, masters for periodic slaves
    std::vector<std::vector<types::global_dof_index>> cell_dofs;
    std::vector<number>                               host_geometry;
    std::vector<types::global_dof_index>              indices(fe.n_dofs_per_cell());
    std::vector<types::global_dof_index>              ghost_indices;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          AssertThrow(cell->reference_cell() == ReferenceCells::Tetrahedron, ExcNotImplemented());
          cell->get_dof_indices(indices);
          for (auto &index : indices)
            index = get_periodic_master(index);
          cell_dofs.push_back(indices);
          colored_graph[0].push_back(cell);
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
      AssertThrow(entries == nullptr || entries->empty() || get_periodic_master(index) != index,
                  ExcMessage(
                    "TetElasticityOperator: only constraints fixing a DoF or periodicity"));
      return true;
    };
    const auto is_prescribed = [&](const types::global_dof_index index)
    {
      return prescribed.size() > 0 && prescribed.is_element(index);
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
              if (is_constrained(index))
                host((dim * cell + c) * nm + i) = numbers::invalid_unsigned_int;
              else
                {
                  const unsigned int local = partitioner->global_to_local(index);
                  AssertThrow(local <= internal::tet_dof_index_mask,
                              ExcMessage("TetElasticityOperator: too many DoFs on a rank"));
                  host((dim * cell + c) * nm + i) =
                    local | (is_prescribed(index) ? internal::tet_prescribed_dof : 0u);
                }
            }
      Kokkos::deep_copy(dof_indices, host);
    }

    {
      const auto to_device = [](const std::vector<unsigned int> &values, const std::string &name)
      {
        Kokkos::View<unsigned int *, DeviceSpace> view(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, name), values.size());
        const auto host = Kokkos::create_mirror_view(view);
        for (std::size_t i = 0; i < values.size(); ++i)
          host(i) = values[i];
        Kokkos::deep_copy(view, host);
        return view;
      };

      std::vector<unsigned int> constrained, fixed;
      for (const auto index : locally_owned)
        {
          if (is_constrained(index))
            constrained.push_back(partitioner->global_to_local(index));
          if (is_constrained(index) || is_prescribed(index))
            fixed.push_back(partitioner->global_to_local(index));
        }
      constrained_dofs = to_device(constrained, "TetElasticityOperator constrained_dofs");
      fixed_dofs       = (fixed.size() == constrained.size()) ?
                           constrained_dofs :
                           to_device(fixed, "TetElasticityOperator fixed_dofs");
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
    for (unsigned int d = 0; d < dim; ++d)
      {
        dbasis[d].resize(nm * n_q_points);
        for (unsigned int i = 0; i < nm; ++i)
          for (unsigned int q = 0; q < n_q_points; ++q)
            dbasis[d][i * n_q_points + q] = fe_scalar.shape_grad(i, quadrature.point(q))[d];
      }
    weights.assign(quadrature.get_weights().begin(), quadrature.get_weights().end());
    kernel = std::make_unique<Kernel>(
      n_owned_cells, dbasis[0], dbasis[1], dbasis[2], Stress{material}, weights);
    if constexpr (linearization_from_solution)
      linearized_kernel = std::make_unique<LinearizedKernel>(
        n_owned_cells, dbasis[0], dbasis[1], dbasis[2], LinearizedStress{material}, weights);
    else if (n_linearization_components == 0)
      setup_stored_kernels();

    shape_gradients = Kokkos::View<number *, DeviceSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "TetElasticityOperator shape_gradients"),
      dim * n_q_points * nm);
    quadrature_weights = Kokkos::View<number *, DeviceSpace>(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "TetElasticityOperator weights"), n_q_points);
    {
      const auto host_gradients = Kokkos::create_mirror_view(shape_gradients);
      const auto host_weights   = Kokkos::create_mirror_view(quadrature_weights);
      for (unsigned int d = 0; d < dim; ++d)
        for (unsigned int q = 0; q < n_q_points; ++q)
          for (unsigned int i = 0; i < nm; ++i)
            host_gradients((d * n_q_points + q) * nm + i) = dbasis[d][i * n_q_points + q];
      for (unsigned int q = 0; q < n_q_points; ++q)
        host_weights(q) = weights[q];
      Kokkos::deep_copy(shape_gradients, host_gradients);
      Kokkos::deep_copy(quadrature_weights, host_weights);
    }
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
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::setup_stored_kernels()
  {
    if (n_linearization_components > 0 &&
        linearization_data.values.extent(0) != n_owned_cells * n_q_points)
      linearization_data.values =
        typename StoredData::ViewType("TetElasticityOperator linearization data",
                                      n_owned_cells * n_q_points);
    store_kernel  = std::make_unique<StoreKernel>(n_owned_cells,
                                                 dbasis[0],
                                                 dbasis[1],
                                                 dbasis[2],
                                                 StoreStress{material, linearization_data},
                                                 weights);
    stored_kernel = std::make_unique<StoredKernel>(n_owned_cells,
                                                   dbasis[0],
                                                   dbasis[1],
                                                   dbasis[2],
                                                   StoredStress{material, linearization_data},
                                                   weights);
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::set_linearization_values(
    const typename StoredData::ViewType &values)
  {
    if constexpr (n_linearization_components > 0)
      {
        AssertThrow(values.extent(0) == n_owned_cells * n_q_points,
                    ExcMessage("set_linearization_values(): other number of points"));
        linearization_data.values = values;
        // the kernels hold a copy of the view
        setup_stored_kernels();
      }
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::set_macroscopic_gradient(
    const Tensor<2, dim> &H)
  {
    static_assert(HasMacroscopicGradient<Material>::value, "needs an AffineGradientMaterial");
    material.H = H;
    kernel->set_stress(Stress{material});
    if (linearized_kernel != nullptr)
      linearized_kernel->set_stress(LinearizedStress{material});
    if (store_kernel != nullptr)
      store_kernel->set_stress(StoreStress{material, linearization_data});
    if (stored_kernel != nullptr)
      stored_kernel->set_stress(StoredStress{material, linearization_data});
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::
    evaluate_residual_and_linearize(VectorType &residual, const VectorType &u)
  {
    if constexpr (linearization_from_solution)
      {
        vmult(residual, u);
      }
    else
      {
        if (store_kernel == nullptr)
          setup_stored_kernels();

        residual = 0.;
        u.update_ghost_values();

        if (n_owned_cells > 0)
          store_kernel->apply(geometry,
                              internal::TetGlobalAccess<number, n_shape_functions>{
                                dof_indices, u.get_values(), residual.get_values()},
                              store_kernel->default_n_teams());
        Kokkos::fence();

        residual.compress(VectorOperation::add);
        u.zero_out_ghost_values();

        copy_constrained_values(residual, u);
      }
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

    constexpr unsigned int fixed = internal::tet_constrained_dof | internal::tet_prescribed_dof;

    if constexpr (linearization_from_solution)
      {
        const bool u_has_ghosts = u.has_ghost_elements();
        if (!u_has_ghosts)
          u.update_ghost_values();

        if (n_owned_cells > 0)
          linearized_kernel->apply(geometry,
                                   internal::TetGlobalAccess<number, n_shape_functions>{
                                     dof_indices,
                                     src.get_values(),
                                     dst.get_values(),
                                     u.get_values(),
                                     fixed},
                                   linearized_kernel->default_n_teams());
        Kokkos::fence();

        if (!u_has_ghosts)
          u.zero_out_ghost_values();
      }
    else
      {
        AssertThrow(stored_kernel != nullptr,
                    ExcMessage("vmult_linearized() needs evaluate_residual_and_linearize() first"));

        if (n_owned_cells > 0)
          stored_kernel->apply(geometry,
                               internal::TetGlobalAccess<number, n_shape_functions>{
                                 dof_indices, src.get_values(), dst.get_values(), nullptr, fixed},
                               stored_kernel->default_n_teams());
        Kokkos::fence();
      }

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();

    copy_constrained_values(dst, src, true);
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::
    compute_linearized_diagonal(VectorType &diagonal, const VectorType &u) const
  {
    constexpr unsigned int nm = n_shape_functions;
    constexpr unsigned int nq = n_q_points;
    // grad u at the point (level 0) or the stored data, folded if the
    // material can
    using PointLinearization   = DiagonalLinearization<dim, number, Material>;
    constexpr bool from_solution = linearization_from_solution;

    AssertThrow(from_solution || stored_kernel != nullptr,
                ExcMessage(
                  "compute_linearized_diagonal() needs evaluate_residual_and_linearize() first"));

    initialize_dof_vector(diagonal);
    const bool u_has_ghosts = u.has_ghost_elements();
    if (from_solution && !u_has_ghosts)
      u.update_ghost_values();

    const internal::TetGlobalAccess<number, nm>     access{dof_indices,
                                                       nullptr,
                                                       diagonal.get_values(),
                                                       u.get_values()};
    const Material                                  point_material = material;
    const StoredData                                stored         = linearization_data;
    const std::size_t                               n_elements     = n_owned_cells;
    const Kokkos::View<const number *, DeviceSpace> G(geometry);
    const Kokkos::View<const number *, DeviceSpace> db(shape_gradients);
    const Kokkos::View<const number *, DeviceSpace> weights(quadrature_weights);

    // the stored data of the kernels with a thread per (cell, quadrature
    // point) is ordered [cell][q]
    constexpr bool per_cell = from_solution || layout == Benchmark::TetLayout::element;

    if constexpr (per_cell)
      {
          Kokkos::parallel_for(
            "TetElasticityOperator diagonal",
            Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_owned_cells),
            KOKKOS_LAMBDA(const std::size_t cell) {
              number r[3][nm];
              for (unsigned int c = 0; c < 3; ++c)
                for (unsigned int i = 0; i < nm; ++i)
                  r[c][i] = 0.;

              // J[d][a] = d xi_d / d x_a
              const number det = G(10 * cell);
              number       J[3][3];
              for (unsigned int d = 0; d < 3; ++d)
                for (unsigned int a = 0; a < 3; ++a)
                  J[d][a] = G(10 * cell + 1 + 3 * d + a);

              for (unsigned int q = 0; q < nq; ++q)
                {
                  Tensor<2, dim, number> grad_u;
                  if (from_solution)
                    {
                      // du[d][c] = d u_c / d xi_d
                      number du[3][3] = {};
                      for (unsigned int c = 0; c < 3; ++c)
                        for (unsigned int i = 0; i < nm; ++i)
                          {
                            const number u_i = access.read_state(c, cell, i);
                            for (unsigned int d = 0; d < 3; ++d)
                              du[d][c] += db((d * nq + q) * nm + i) * u_i;
                          }
                      for (unsigned int c = 0; c < 3; ++c)
                        for (unsigned int a = 0; a < 3; ++a)
                          grad_u[c][a] = du[0][c] * J[0][a] + du[1][c] * J[1][a] + du[2][c] * J[2][a];
                    }

                  // level 0: no component, nothing read
                  const auto prepared =
                    PointLinearization::prepare(point_material,
                                                grad_u,
                                                stored.get(StoredKernel::point_index(cell, q, n_elements)));

                  // C[c][j][l]
                  const number JxW = det * weights(q);
                  number       C[3][3][3];
                  for (unsigned int c = 0; c < 3; ++c)
                    for (unsigned int j = 0; j < 3; ++j)
                      {
                        Tensor<2, dim, number> direction;
                        for (unsigned int a = 0; a < 3; ++a)
                          direction[c][a] = J[j][a];
                        const Tensor<2, dim, number> dP =
                          PointLinearization::linearized_stress(point_material, prepared, direction);
                        for (unsigned int l = 0; l < 3; ++l)
                          C[c][j][l] =
                            JxW * (dP[c][0] * J[l][0] + dP[c][1] * J[l][1] + dP[c][2] * J[l][2]);
                      }

                  for (unsigned int i = 0; i < nm; ++i)
                    {
                      number b[3];
                      for (unsigned int d = 0; d < 3; ++d)
                        b[d] = db((d * nq + q) * nm + i);
                      for (unsigned int c = 0; c < 3; ++c)
                        {
                          number sum = 0.;
                          for (unsigned int j = 0; j < 3; ++j)
                            for (unsigned int l = 0; l < 3; ++l)
                              sum += b[j] * b[l] * C[c][j][l];
                          r[c][i] += sum;
                        }
                    }
                }

              for (unsigned int c = 0; c < 3; ++c)
                for (unsigned int i = 0; i < nm; ++i)
                  access.write(c, cell, i, r[c][i]);
            });
      }
    else if (n_owned_cells > 0)
      {
        // A team works on a batch of cells: one thread per (cell, quadrature
        // point) reads the data and leaves the symmetric part of C^c in
        // shared memory, 18 numbers per point; then one thread per (cell,
        // shape function) sums over the points.
        constexpr unsigned int n_sym      = 18;
        constexpr unsigned int block_size = 256;
        static_assert(nq <= block_size && nm <= block_size, "more threads per team needed");
        constexpr unsigned int by_threads = block_size / (nq > nm ? nq : nm);
        constexpr unsigned int by_memory  = 32768u / (n_sym * nq * sizeof(number));
        constexpr unsigned int batch =
          (by_threads < by_memory) ? by_threads : (by_memory > 0u ? by_memory : 1u);
        constexpr bool one_thread_per_team =
          std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

        const std::size_t  n_batches  = (n_owned_cells + batch - 1) / batch;
        const std::size_t  amortized  = (n_batches + 15) / 16;
        const unsigned int n_teams    = (n_batches <= 512) ? n_batches :
                                                             (amortized > 512 ? amortized : 512);
        const unsigned int shmem_size = batch * nq * n_sym * sizeof(number);

        using member_type = Kokkos::TeamPolicy<DeviceSpace::execution_space>::member_type;
        Kokkos::TeamPolicy<DeviceSpace::execution_space> policy(n_teams,
                                                                one_thread_per_team ? 1 :
                                                                                      block_size);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

        Kokkos::parallel_for(
          "TetElasticityOperator diagonal, per point", policy, KOKKOS_LAMBDA(member_type team) {
            number *S = (number *)team.team_shmem().get_shmem(shmem_size);

            const unsigned int rank        = team.team_rank();
            const unsigned int team_size   = team.team_size();
            const unsigned int league_size = team.league_size();

            for (std::size_t b = team.league_rank(); b < n_batches; b += league_size)
              {
                const std::size_t  first     = b * batch;
                const std::size_t  remaining = n_elements - first;
                const unsigned int n = (batch < remaining) ? batch : (unsigned int)remaining;

                for (unsigned int tid = rank; tid < batch * nq; tid += team_size)
                  {
                    const unsigned int e = tid / nq;
                    const unsigned int q = tid % nq;
                    if (e < n)
                      {
                        const std::size_t cell = first + e;

                        // J[d][a] = d xi_d / d x_a
                        const number JxW = G(10 * cell) * weights(q);
                        number       J[3][3];
                        for (unsigned int d = 0; d < 3; ++d)
                          for (unsigned int a = 0; a < 3; ++a)
                            J[d][a] = G(10 * cell + 1 + 3 * d + a);

                        const auto prepared = PointLinearization::prepare(
                          point_material,
                          Tensor<2, dim, number>(),
                          stored.get(StoredKernel::point_index(cell, q, n_elements)));

                        for (unsigned int c = 0; c < 3; ++c)
                          {
                            number C[3][3];
                            for (unsigned int j = 0; j < 3; ++j)
                              {
                                Tensor<2, dim, number> direction;
                                for (unsigned int a = 0; a < 3; ++a)
                                  direction[c][a] = J[j][a];
                                const Tensor<2, dim, number> dP =
                                  PointLinearization::linearized_stress(point_material,
                                                                        prepared,
                                                                        direction);
                                for (unsigned int l = 0; l < 3; ++l)
                                  C[j][l] = JxW * (dP[c][0] * J[l][0] + dP[c][1] * J[l][1] +
                                                   dP[c][2] * J[l][2]);
                              }
                            number *s = S + (tid * 3 + c) * 6;
                            s[0]      = C[0][0];
                            s[1]      = C[1][1];
                            s[2]      = C[2][2];
                            s[3]      = C[0][1] + C[1][0];
                            s[4]      = C[0][2] + C[2][0];
                            s[5]      = C[1][2] + C[2][1];
                          }
                      }
                  }
                team.team_barrier();

                for (unsigned int tid = rank; tid < batch * nm; tid += team_size)
                  {
                    const unsigned int e = tid / nm;
                    const unsigned int i = tid % nm;
                    if (e < n)
                      {
                        number r[3] = {0., 0., 0.};
                        for (unsigned int q = 0; q < nq; ++q)
                          {
                            const number b0 = db((0 * nq + q) * nm + i);
                            const number b1 = db((1 * nq + q) * nm + i);
                            const number b2 = db((2 * nq + q) * nm + i);
                            const number w[6] = {b0 * b0, b1 * b1, b2 * b2, b0 * b1, b0 * b2, b1 * b2};
                            const number *s   = S + (e * nq + q) * 18;
                            for (unsigned int c = 0; c < 3; ++c)
                              for (unsigned int k = 0; k < 6; ++k)
                                r[c] += w[k] * s[6 * c + k];
                          }
                        for (unsigned int c = 0; c < 3; ++c)
                          access.write(c, first + e, i, r[c]);
                      }
                  }
                team.team_barrier();
              }
          });
      }
    Kokkos::fence();

    diagonal.compress(VectorOperation::add);
    if (from_solution && !u_has_ghosts)
      u.zero_out_ghost_values();

    const auto constrained     = fixed_dofs;
    number    *diagonal_values = diagonal.get_values();
    Kokkos::parallel_for(
      "TetElasticityOperator diagonal, constrained DoFs",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, constrained.extent(0)),
      KOKKOS_LAMBDA(const unsigned int i) { diagonal_values[constrained(i)] = 1.; });
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  template <typename MatrixAccess>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::add_linearized_matrix(
    const MatrixAccess &matrix) const
  {
    AssertThrow(fe_degree == 1, ExcNotImplemented());
    AssertThrow(!linearization_from_solution,
                ExcMessage(
                  "add_linearized_matrix() reads the stored data: not at storage level 0."));
    AssertThrow(stored_kernel != nullptr,
                ExcMessage(
                  "add_linearized_matrix() needs evaluate_residual_and_linearize() first"));

    if constexpr (fe_degree == 1 && !linearization_from_solution)
      {
        constexpr unsigned int nm = n_shape_functions;
        constexpr unsigned int nq = n_q_points;
        constexpr unsigned int skipped =
          internal::tet_constrained_dof | internal::tet_prescribed_dof;
        using PointLinearization = DiagonalLinearization<dim, number, Material>;

        const Kokkos::View<const unsigned int *, DeviceSpace> indices(dof_indices);
        const Material                                        point_material = material;
        const StoredData                                      stored         = linearization_data;
        const std::size_t                                     n_elements     = n_owned_cells;
        const Kokkos::View<const number *, DeviceSpace>       G(geometry);
        const Kokkos::View<const number *, DeviceSpace>       db(shape_gradients);
        const Kokkos::View<const number *, DeviceSpace>       weights(quadrature_weights);

        Kokkos::parallel_for(
          "TetElasticityOperator linearized matrix",
          Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_owned_cells),
          KOKKOS_LAMBDA(const std::size_t cell) {
            // J[d][a] = d xi_d / d x_a
            const number det = G(10 * cell);
            number       J[3][3];
            for (unsigned int d = 0; d < 3; ++d)
              for (unsigned int a = 0; a < 3; ++a)
                J[d][a] = G(10 * cell + 1 + 3 * d + a);

            number A[3][3][3][3];
            for (unsigned int e = 0; e < 3; ++e)
              for (unsigned int a = 0; a < 3; ++a)
                for (unsigned int c = 0; c < 3; ++c)
                  for (unsigned int b = 0; b < 3; ++b)
                    A[e][a][c][b] = 0.;
            for (unsigned int q = 0; q < nq; ++q)
              {
                const auto prepared =
                  PointLinearization::prepare(point_material,
                                              Tensor<2, dim, number>(),
                                              stored.get(
                                                StoredKernel::point_index(cell, q, n_elements)));
                const number JxW = det * weights(q);
                for (unsigned int c = 0; c < 3; ++c)
                  for (unsigned int b = 0; b < 3; ++b)
                    {
                      Tensor<2, dim, number> direction;
                      direction[c][b] = 1.;
                      const Tensor<2, dim, number> dP =
                        PointLinearization::linearized_stress(point_material, prepared, direction);
                      for (unsigned int e = 0; e < 3; ++e)
                        for (unsigned int a = 0; a < 3; ++a)
                          A[e][a][c][b] += JxW * dP[e][a];
                    }
              }

            // the gradients, constant on the cell
            number grad[nm][3];
            for (unsigned int i = 0; i < nm; ++i)
              for (unsigned int a = 0; a < 3; ++a)
                grad[i][a] =
                  db(i) * J[0][a] + db(nq * nm + i) * J[1][a] + db(2 * nq * nm + i) * J[2][a];

            for (unsigned int c = 0; c < 3; ++c)
              for (unsigned int k = 0; k < nm; ++k)
                {
                  const unsigned int column = indices((3 * cell + c) * nm + k);
                  if (column & skipped)
                    continue;
                  // M[e][a] = (A grad phi_k)[e][a]
                  number M[3][3];
                  for (unsigned int e = 0; e < 3; ++e)
                    for (unsigned int a = 0; a < 3; ++a)
                      M[e][a] = A[e][a][c][0] * grad[k][0] + A[e][a][c][1] * grad[k][1] +
                                A[e][a][c][2] * grad[k][2];
                  for (unsigned int e = 0; e < 3; ++e)
                    for (unsigned int i = 0; i < nm; ++i)
                      {
                        const unsigned int row = indices((3 * cell + e) * nm + i);
                        if (row & skipped)
                          continue;
                        matrix.add(row & internal::tet_dof_index_mask,
                                   column & internal::tet_dof_index_mask,
                                   grad[i][0] * M[e][0] + grad[i][1] * M[e][1] +
                                     grad[i][2] * M[e][2]);
                      }
                }
          });
        Kokkos::fence();
      }
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  std::array<double, 3 * 3 + 2>
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::integrate_stress(
    const VectorType &u) const
  {
    constexpr unsigned int nm     = n_shape_functions;
    constexpr unsigned int nq     = n_q_points;
    constexpr unsigned int n_sums = dim * dim + 2;

    const Kokkos::View<double *[n_sums], DeviceSpace> sums("TetElasticityOperator stress sums",
                                                           n_owned_cells);
    const internal::TetGlobalAccess<number, nm>       access{dof_indices, u.get_values(), nullptr};
    const Material                                    point_material = material;
    const Kokkos::View<const number *, DeviceSpace>   G(geometry);
    const Kokkos::View<const number *, DeviceSpace>   db(shape_gradients);
    const Kokkos::View<const number *, DeviceSpace>   weights(quadrature_weights);

    u.update_ghost_values();
    Kokkos::parallel_for(
      "TetElasticityOperator stress sums",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_owned_cells),
      KOKKOS_LAMBDA(const std::size_t cell) {
        // J[d][a] = d xi_d / d x_a
        const number det = G(10 * cell);
        number       J[3][3];
        for (unsigned int d = 0; d < 3; ++d)
          for (unsigned int a = 0; a < 3; ++a)
            J[d][a] = G(10 * cell + 1 + 3 * d + a);
        number values[3][nm];
        for (unsigned int c = 0; c < 3; ++c)
          for (unsigned int i = 0; i < nm; ++i)
            values[c][i] = access.read(c, cell, i);

        double local[n_sums] = {};
        for (unsigned int q = 0; q < nq; ++q)
          {
            Tensor<2, dim, number> grad_u;
            for (unsigned int i = 0; i < nm; ++i)
              for (unsigned int a = 0; a < 3; ++a)
                {
                  const number grad = db((0 * nq + q) * nm + i) * J[0][a] +
                                      db((1 * nq + q) * nm + i) * J[1][a] +
                                      db((2 * nq + q) * nm + i) * J[2][a];
                  for (unsigned int c = 0; c < 3; ++c)
                    grad_u[c][a] += values[c][i] * grad;
                }
            const Tensor<2, dim, number> P = point_material.stress(grad_u);
            Tensor<2, dim, number>       F = total_gradient(point_material, grad_u);
            for (unsigned int d = 0; d < 3; ++d)
              F[d][d] += number(1.);
            const double JxW = static_cast<double>(det * weights(q));
            for (unsigned int d = 0; d < 3; ++d)
              for (unsigned int e = 0; e < 3; ++e)
                local[3 * d + e] += static_cast<double>(P[d][e]) * JxW;
            local[9] += JxW;
            local[10] += static_cast<double>(determinant(F)) * JxW;
          }
        for (unsigned int k = 0; k < n_sums; ++k)
          sums(cell, k) = local[k];
      });
    Kokkos::fence();
    u.zero_out_ghost_values();

    std::array<double, n_sums> result;
    for (unsigned int k = 0; k < n_sums; ++k)
      {
        double sum = 0.;
        Kokkos::parallel_reduce(
          "TetElasticityOperator stress sum",
          Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_owned_cells),
          KOKKOS_LAMBDA(const std::size_t cell, double &partial) { partial += sums(cell, k); },
          sum);
        result[k] = sum;
      }
    for (double &value : result)
      value = Utilities::MPI::sum(value, partitioner->get_mpi_communicator());
    return result;
  }



  template <int fe_degree,
            typename number,
            typename Material,
            unsigned int         n_q_points,
            Benchmark::TetLayout layout>
  void
  TetElasticityOperator<fe_degree, number, Material, n_q_points, layout>::copy_constrained_values(
    VectorType       &dst,
    const VectorType &src,
    const bool        linearized) const
  {
    const auto    constrained = linearized ? fixed_dofs : constrained_dofs;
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
