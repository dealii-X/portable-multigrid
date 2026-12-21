#ifndef portable_elasticity_operator_h
#define portable_elasticity_operator_h

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/portable_matrix_free.h>
#include <deal.II/matrix_free/shape_info.h>
#include <deal.II/matrix_free/tools.h>

#include <array>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "base/portable_laplace_operator_base.h"
#include "base/portable_operator_info_base.h"
#include "base/portable_tight_cell_loop_data.h"
#include "kernels/bk3_elasticity_kokkos_kernel.h"
#include "kernels/elasticity_benchmark_kernel.h"
#include "kernels/elasticity_benchmark_kernel_portable.h"
#include "kernels/portable_elasticity_diagonal_kernel.h"
#include "kernels/portable_local_elasticity_operator.h"
#include "matrix_free_dealii/portable_batched_cell_loop.h"
#include "matrix_free_dealii/portable_batched_fe_evaluation.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace internal
  {
    // Access of Benchmark::LinearElasticityKernel to a global vector through
    // the DoF indices of one color: node (i, j, k) is the
    // lexicographic DoF i + nm (j + nm k) of the component, Dirichlet DoFs
    // read as zero and are not written, the elements of the padded last
    // batch are skipped.
    template <typename number, unsigned int nm>
    struct BenchmarkGlobalAccess
    {
      Copy::Portable::internal::batched::DoFIndices dof_indices;
      const number                                 *src;
      number                                       *dst;
      std::size_t                                   n_cells;
      bool                                          use_coloring;

      KOKKOS_INLINE_FUNCTION unsigned int
      index(const int c, const std::size_t cell, const int i, const int j, const int k) const
      {
        return dof_indices(i + nm * (j + nm * k) + nm * nm * nm * c, cell);
      }

      KOKKOS_INLINE_FUNCTION number
      read(const int c, const std::size_t cell, const int i, const int j, const int k) const
      {
        if (cell >= n_cells)
          return 0;
        const unsigned int dof = index(c, cell, i, j, k);
        return (dof == numbers::invalid_unsigned_int) ? number(0) : src[dof];
      }

      KOKKOS_INLINE_FUNCTION void
      write(const int         c,
            const std::size_t cell,
            const int         i,
            const int         j,
            const int         k,
            const number      value) const
      {
        if (cell >= n_cells)
          return;
        const unsigned int dof = index(c, cell, i, j, k);
        if (dof == numbers::invalid_unsigned_int)
          return;
        if (use_coloring)
          dst[dof] += value;
        else
          Kokkos::atomic_add(&dst[dof], value);
      }
    };



    // Material::stress() on the arrays of the benchmark kernels
    template <typename number, typename Material>
    struct BenchmarkStress
    {
      Material material;

      DEAL_II_HOST_DEVICE void
      operator()(const number (&grad)[3][3], number (&P)[3][3]) const
      {
        Tensor<2, 3, number> grad_u;
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            grad_u[i][j] = grad[i][j];
        const Tensor<2, 3, number> stress = material.stress(grad_u);
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            P[i][j] = stress[i][j];
      }
    };



    // dst[indices(i)] = value
    template <typename number>
    void
    set_values(const Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> &indices,
               const number                                                            value,
               number                                                                 *dst)
    {
      Kokkos::parallel_for(
        "ElasticityOperator set values",
        Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(0,
                                                                                 indices.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) { dst[indices(i)] = value; });
      Kokkos::fence();
    }



    // dst[indices(i)] = src[indices(i)]
    template <typename number>
    void
    copy_values(const Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> &indices,
                const number                                                           *src,
                number                                                                 *dst)
    {
      Kokkos::parallel_for(
        "ElasticityOperator copy values",
        Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(0,
                                                                                 indices.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) { dst[indices(i)] = src[indices(i)]; });
      Kokkos::fence();
    }



    // The geometry of the cells of one color in the layout of
    // Benchmark::LinearElasticityKernel: [cell][entry][a][b][c] with entry 0 =
    // JxW and 1 + 3 d + e = d xi_d / d x_e, x along a (the point
    // a + nq (b + nq c) of deal.II), zero for the padding.
    template <int dim, typename number, int nq>
    Kokkos::View<number *, MemorySpace::Default::kokkos_space>
    benchmark_geometry(const typename MatrixFree<dim, number>::PrecomputedData &data,
                       const std::size_t                                        n_cells_padded)
    {
      constexpr int n_points = nq * nq * nq;

      Kokkos::View<number *, MemorySpace::Default::kokkos_space> G("benchmark_geometry",
                                                                   n_cells_padded * 10 * n_points);
      Kokkos::parallel_for(
        "ElasticityOperator benchmark geometry",
        Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(0,
                                                                                 data.n_cells *
                                                                                   n_points),
        KOKKOS_LAMBDA(const int index) {
          const int cell = index / n_points;
          const int q    = index % n_points;
          const int a    = q % nq;
          const int b    = (q / nq) % nq;
          const int c    = q / (nq * nq);

          const std::size_t base =
            static_cast<std::size_t>(cell) * 10 * n_points + (a * nq + b) * nq + c;
          G(base) = data.JxW_value(cell, q);

          const unsigned int inv_jac_idx = data.inv_jacobian_index(cell, q);
          const bool         cartesian =
            data.cell_type(cell) == ::dealii::internal::MatrixFreeFunctions::cartesian;
          for (int d = 0; d < dim; ++d)
            for (int e = 0; e < dim; ++e)
              G(base + (1 + 3 * d + e) * n_points) =
                (cartesian && d != e) ? number(0) : data.inv_jacobian(inv_jac_idx, d, e);
        });
      return G;
    }
  } // namespace internal



  // (grad v, material.stress(grad u)) for a vector-valued FE_Q system with
  // dim components. vmult() uses the batched FEEvaluation;
  // ElasticityOperatorDealii is the same with deal.II's cell-wise one.
  template <int dim,
            int fe_degree,
            typename number,
            typename Material = LinearElasticMaterial<dim, number>,
            int n_q_points_1d = fe_degree + 1>
  class ElasticityOperator
    : public LaplaceOperatorBase<dim,
                                 LinearAlgebra::distributed::Vector<number, MemorySpace::Default>>
  {
  public:
    using VectorType = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;

    // cells_per_batch: the batch of vmult_batched(), vmult_fused() and the
    // benchmark and BK3 kernels; 0 = batched::default_batch_size() for all.
    // constraints: Dirichlet (no entries), hanging nodes, or on a mesh without
    // them periodicity u_s = u_m: P^T A P, dst[s] = src[s]. With periodicity
    // on several ranks overlap_communication_computation is ignored.
    ElasticityOperator(const DoFHandler<dim>           &dof_handler,
                       const AffineConstraints<number> &constraints,
                       const Material                  &material,
                       const bool                       overlap_communication_computation,
                       const unsigned int               cells_per_batch = 0);

    void
    vmult(VectorType &dst, const VectorType &src) const override;

    void
    vmult_batched(VectorType &dst, const VectorType &src) const;

    // The kernel of the dealii-X benchmarks (kernels/elasticity_benchmark_kernel.h)
    // on the geometry of cell_data, with gather and scatter on the global
    // vectors: dim = 3, no hanging nodes.
    void
    vmult_benchmark(VectorType &dst, const VectorType &src) const;

    // the BK3-style counterpart of the benchmark kernel
    // (kernels/bk3_elasticity_kokkos_kernel.h: shape data in shared memory,
    // gather and scatter as steps of their own, BK3's persistent teams)
    void
    vmult_bk3(VectorType &dst, const VectorType &src) const;

    // the portable successor of the benchmark kernel
    // (kernels/elasticity_benchmark_kernel_portable.h: components swept
    // together, its own batch size and persistent teams)
    void
    vmult_portable(VectorType &dst, const VectorType &src) const;

    // vmult_batched() with the stress computed inside evaluate_and_apply()
    void
    vmult_fused(VectorType &dst, const VectorType &src) const;

    // numbers per quadrature point the residual stores for the linearized
    // operator (MaterialLinearization): dim^2 for grad u, 0 for the linear
    // material, which stores nothing
    static constexpr unsigned int n_linearization_components =
      MaterialLinearization<dim, number, Material>::Data::n_components;

    // storage level 0 (RecomputedLinearization): vmult_linearized() recomputes
    // grad u from its argument u
    static constexpr bool linearization_from_solution =
      MaterialLinearization<dim, number, Material>::from_solution;

    // R(u) as vmult_batched() / vmult_fused(); stores nothing, the
    // linearization point stays (line search trials, frozen tangent)
    void
    evaluate_residual(VectorType &residual, const VectorType &u) const;

    // The element matrices of the operator linearized at the data stored by
    // evaluate_residual_and_linearize(), added on the device:
    // matrix.add(row, column, value) (DEAL_II_HOST_DEVICE, called
    // concurrently) gets the DoF indices of the vectors of this operator,
    // owned DoFs first, then ghosts. Rows and columns of constrained DoFs are
    // left out. Owned cells only; no hanging nodes; not at storage level 0.
    template <typename MatrixAccess>
    void
    add_linearized_matrix(const MatrixAccess &matrix) const;

    // for an AffineGradientMaterial: H of all later calls. The linearization
    // data stored with the old H stay until evaluate_residual_and_linearize().
    void
    set_macroscopic_gradient(const Tensor<2, dim> &H);

    // the integrals over the domain of P = material.stress(grad u)
    // (row-major, dim * dim numbers), of 1 and of det(F), summed over the
    // ranks: for volume averages such as the macroscopic stress
    std::array<double, dim * dim + 2>
    integrate_stress(const VectorType &u) const;

    // dst_d = slope_d (x_d - origin_d) at the nodes, zero on the constrained
    // DoFs. The nodes are placed multilinearly between the vertices; throws
    // on all ranks if a cell, face or line has a manifold other than the flat
    // one, or if there are hanging nodes.
    void
    interpolate_linear_field(VectorType           &dst,
                             const Point<dim>     &origin,
                             const Tensor<1, dim> &slope) const;

    void
    evaluate_residual_fused(VectorType &residual, const VectorType &u) const;

    // R(u), storing the material's linearization data at all quadrature
    // points: u becomes the linearization point of vmult_linearized*()
    void
    evaluate_residual_and_linearize(VectorType &residual, const VectorType &u);

    void
    evaluate_residual_and_linearize_fused(VectorType &residual, const VectorType &u);

    // the operator linearized at u, as vmult_batched() / vmult_fused(): u is
    // the u of the last evaluate_residual_and_linearize*() call. The stored
    // levels read their data and not u; level 0 reads u (with its ghost values
    // updated here unless u has them already), with twice the team memory.
    void
    vmult_linearized(VectorType &dst, const VectorType &src, const VectorType &u) const;

    void
    vmult_linearized_fused(VectorType &dst, const VectorType &src, const VectorType &u) const;

    // the stored linearization data, shared with an operator of another
    // number type on the same mesh (same storage type and point order)
    const auto &
    get_linearization_values() const
    {
      return linearization_data.values;
    }

    template <typename ViewType>
    void
    set_linearization_values(const ViewType &values)
    {
      AssertThrow(values.extent(0) == n_q_points_total,
                  ExcMessage("set_linearization_values(): other number of points"));
      linearization_data.values = values;
    }

    // the diagonal of the operator linearized at u, 1 on the constrained DoFs,
    // with kernels/portable_elasticity_diagonal_kernel.h; with hanging nodes
    // with MatrixFreeTools::compute_diagonal()
    void
    compute_linearized_diagonal(VectorType &diagonal, const VectorType &u) const;

    void
    vmult_dummy(VectorType       &dst,
                const VectorType &src,
                const bool        ghost_exchange_on,
                const bool        computation_on) const override;

    void
    Tvmult(VectorType &dst, const VectorType &src) const override;

    void
    initialize_dof_vector(VectorType &vec) const override;

    void
    compute_diagonal() override;

    std::shared_ptr<DiagonalMatrix<VectorType>>
    get_matrix_diagonal_inverse() const override;

    types::global_dof_index
    m() const override;

    types::global_dof_index
    n() const override;

    number
    el(const types::global_dof_index row, const types::global_dof_index col) const override;

    const Material &
    get_material() const;

    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const override;

    const DoFHandler<dim> &
    get_dof_handler() const override;

    const typename OperatorInfoBase<dim>::ColoredGraph &
    get_colored_graph() const override;

    bool
    use_overlap_communication_computation() const override;

    types::global_dof_index
    get_periodic_master(const types::global_dof_index dof) const override;

    // cells per batch on color 0
    unsigned int
    cells_per_batch_batched() const;

    unsigned int
    cells_per_batch_benchmark() const;

    unsigned int
    cells_per_batch_bk3() const;

    unsigned int
    cells_per_batch_portable() const;

  private:
    using BatchedPrecomputedData = Copy::Portable::internal::batched::PrecomputedData<dim, number>;
    using BatchedFEEvaluation =
      Copy::Portable::internal::batched::FEEvaluation<dim, fe_degree, n_q_points_1d, dim, number>;
    using BatchedLocalOperator =
      LocalElasticityOperator<dim, fe_degree, n_q_points_1d, number, Material, BatchedFEEvaluation>;
    using FusedLocalOperator = LocalElasticityOperator<dim,
                                                       fe_degree,
                                                       n_q_points_1d,
                                                       number,
                                                       Material,
                                                       BatchedFEEvaluation,
                                                       true>;
    template <bool fused, bool linearize>
    using LinearizationLocalOperator = LocalElasticityLinearizationOperator<dim,
                                                                            fe_degree,
                                                                            n_q_points_1d,
                                                                            number,
                                                                            Material,
                                                                            BatchedFEEvaluation,
                                                                            fused,
                                                                            linearize>;

    template <bool fused>
    void
    residual_and_store(VectorType &residual, const VectorType &u);

    template <bool fused>
    void
    linearized_vmult(VectorType &dst, const VectorType &src) const;

    template <bool fused>
    void
    linearized_vmult_recompute(VectorType       &dst,
                               const VectorType &src,
                               const VectorType &u) const;

    void
    linearized_diagonal_kernel(VectorType &diagonal, const VectorType &u) const;

    // owned + ghost entries, what a DeviceVector over vec.get_values() spans
    static unsigned int
    mpi_local_size(const VectorType &vec)
    {
      return vec.locally_owned_size() +
             (vec.get_partitioner() ? vec.get_partitioner()->n_ghost_indices() : 0);
    }

    // batched cell loop over one color for vmult_dummy(), no fence
    void
    launch_color(const unsigned int          color,
                 const DeviceVector<number> &src,
                 const DeviceVector<number> &dst) const;

    // the linear material with the benchmark's own arithmetic
    static constexpr bool is_linear_material =
      std::is_same_v<Material, LinearElasticMaterial<dim, number>>;
    using BenchmarkStress = std::conditional_t<is_linear_material,
                                               Benchmark::LinearElasticStress<number>,
                                               internal::BenchmarkStress<number, Material>>;

    BenchmarkStress
    benchmark_stress() const
    {
      if constexpr (is_linear_material)
        return {material.lambda, material.mu};
      else
        return {material};
    }
    using BenchmarkKernel =
      Benchmark::LinearElasticityKernel<number, fe_degree + 1, n_q_points_1d, BenchmarkStress>;
    using BK3Kernel =
      BK3::Parallel::ElasticityKernel<number, fe_degree + 1, n_q_points_1d, BenchmarkStress>;
    using PortableKernel = Benchmark::
      PortableLinearElasticityKernel<number, fe_degree + 1, n_q_points_1d, BenchmarkStress>;

    enum class KernelKind
    {
      benchmark,
      bk3,
      portable
    };

    // the benchmark kernel, its BK3-style counterpart or its portable successor
    template <KernelKind kind>
    void
    kernel_vmult(VectorType &dst, const VectorType &src) const;

    static constexpr bool has_benchmark_kernel = dim == 3;

    // on any rank; vmult_benchmark() and the BK3 kernels do not support them
    bool has_hanging_nodes = false;

    // each slave s in the local_to_global maps of mf becomes its master, for
    // all kernels; s stays one of constrained_dofs
    void
    replace_periodic_slaves(const MatrixFree<dim, number> &mf) const;

    std::unordered_map<types::global_dof_index, types::global_dof_index> periodic_masters;

    // compute_linearized_diagonal() with MatrixFreeTools::compute_diagonal(),
    // for matrix_free != nullptr; level 0: from the data of its base material,
    // stored for this call
    void
    compute_linearized_diagonal_dealii(VectorType &diagonal, const VectorType &u) const;

    void
    set_constrained_values(const number value, VectorType &dst) const;

    void
    copy_constrained_values(const VectorType &src, VectorType &dst) const;

    // the geometry, shape data and DoF indices of a Portable::MatrixFree that
    // exists only in the constructor
    Copy::Portable::internal::batched::CellLoopData<dim, number> cell_data;

    const DoFHandler<dim> *dof_handler;

    // locally owned, all constraints (also hanging nodes)
    Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> constrained_dofs;

    // set only where compute_linearized_diagonal_dealii() is needed: with
    // hanging nodes on any rank or a basis without tensor_symmetric kernels
    std::shared_ptr<const MatrixFree<dim, number>> matrix_free;

    // cells per batch of all batched variants
    unsigned int requested_batch_size;

    // per color, for vmult_benchmark()
    std::vector<BenchmarkKernel>                                            benchmark_kernels;
    std::vector<BK3Kernel>                                                  bk3_kernels;
    std::vector<PortableKernel>                                             portable_kernels;
    // set up by the first call of one of them, as large as the geometry in cell_data
    mutable std::vector<Kokkos::View<number *, MemorySpace::Default::kokkos_space>>
      benchmark_geometry;

    // the linearization data of the last evaluate_residual_and_linearize*()
    typename LinearizationLocalOperator<false, true>::StoredData linearization_data;


    // quadrature points of all colors
    std::size_t n_q_points_total = 0;

    // the colored graph of the MatrixFree without the FilteredIterator wrapper
    typename OperatorInfoBase<dim>::ColoredGraph colored_graph;

    Material material;

    std::shared_ptr<DiagonalMatrix<VectorType>> inverse_diagonal_entries;
  };



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::ElasticityOperator(
    const DoFHandler<dim>           &dof_handler,
    const AffineConstraints<number> &constraints,
    const Material                  &material,
    const bool                       overlap_communication_computation,
    const unsigned int               cells_per_batch)
    : dof_handler(&dof_handler)
    , requested_batch_size(cells_per_batch > 0 ?
                             cells_per_batch :
                             Copy::Portable::internal::batched::default_batch_size(
                               Utilities::pow(n_q_points_1d, dim - 1)))
    , material(material)
  {
    AssertDimension(dof_handler.get_fe().n_components(), dim);

    const MappingQ<dim> mapping(fe_degree);

    typename MatrixFree<dim, number>::AdditionalData additional_data;
    additional_data.mapping_update_flags              = update_gradients | update_JxW_values;

    // MatrixFree finds the cells next to other ranks by their vertices, not
    // those coupled through the periodicity only: no overlap then
    periodic_masters    = make_periodic_masters(dof_handler, constraints);
    const MPI_Comm comm = dof_handler.get_mpi_communicator();
    additional_data.overlap_communication_computation =
      overlap_communication_computation &&
      !(Utilities::MPI::n_mpi_processes(comm) > 1 &&
        Utilities::MPI::logical_or(!periodic_masters.empty(), comm));

    const auto mf = std::make_shared<MatrixFree<dim, number>>();
    mf->reinit(
      mapping, dof_handler, constraints, QGauss<1>(n_q_points_1d), additional_data);
    colored_graph = make_colored_graph<dim>(mf->get_colored_graph());

    // before make_cell_loop_data() copies the DoF indices
    if (!periodic_masters.empty())
      replace_periodic_slaves(*mf);
    cell_data = Copy::Portable::internal::batched::make_cell_loop_data(*mf);

    bool use_dealii_diagonal = false;
    for (const auto &data : cell_data.colors)
      {
        n_q_points_total +=
          static_cast<std::size_t>(data.n_cells) * Utilities::pow(n_q_points_1d, dim);

        using ElementType = ::dealii::internal::MatrixFreeFunctions::ElementType;
        if (data.n_cells > 0 && data.element_type < ElementType::tensor_symmetric)
          use_dealii_diagonal = true;

        const auto masks =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), data.constraint_mask);
        for (unsigned int i = 0; i < masks.size(); ++i)
          if (masks(i) != dealii::internal::MatrixFreeFunctions::ConstraintKinds::unconstrained)
            has_hanging_nodes = true;
      }
    {
      has_hanging_nodes = Utilities::MPI::logical_or(has_hanging_nodes, comm);
      use_dealii_diagonal =
        Utilities::MPI::logical_or(use_dealii_diagonal || has_hanging_nodes, comm);
    }
    // the diagonal of deal.II's MatrixFreeTools needs its vector layout
    if (use_dealii_diagonal)
      matrix_free = mf;
    else
      use_tight_partitioner(cell_data, dof_handler);

    {
      const auto               &partitioner = cell_data.partitioner;
      std::vector<unsigned int> constrained;
      for (const auto index : dof_handler.locally_owned_dofs())
        if (constraints.is_constrained(index))
          constrained.push_back(partitioner ? partitioner->global_to_local(index) : index);

      constrained_dofs = Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("ElasticityOperator constrained_dofs", Kokkos::WithoutInitializing),
        constrained.size());
      const auto host = Kokkos::create_mirror_view(constrained_dofs);
      for (std::size_t i = 0; i < constrained.size(); ++i)
        host(i) = constrained[i];
      Kokkos::deep_copy(constrained_dofs, host);
    }

    if constexpr (has_benchmark_kernel)
      {
        // 1D shape values of FE_Q and collocation derivatives on the Gauss points
        const dealii::internal::MatrixFreeFunctions::ShapeInfo<number> shape_info(
          QGauss<1>{n_q_points_1d}, dof_handler.get_fe().base_element(0));
        const auto               &univariate = shape_info.data.front();
        const std::vector<number> basis(univariate.shape_values.begin(),
                                        univariate.shape_values.end());
        const std::vector<number> dbasis(univariate.shape_gradients_collocation.begin(),
                                         univariate.shape_gradients_collocation.end());

        for (unsigned int color = 0; color < colored_graph.size(); ++color)
          {
            const auto &data = cell_data.colors[color];

            benchmark_kernels.emplace_back(
              data.n_cells, requested_batch_size, basis, dbasis, benchmark_stress());
            bk3_kernels.emplace_back(
              data.n_cells, requested_batch_size, basis, dbasis, benchmark_stress());
            // its own batch size; reads no geometry beyond data.n_cells
            portable_kernels.emplace_back(data.n_cells, basis, dbasis, benchmark_stress());
          }
      }
  }

  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::replace_periodic_slaves(
    const MatrixFree<dim, number> &mf) const
  {
    const auto &partitioner = mf.get_vector_partitioner();

    for (unsigned int color = 0; color < colored_graph.size(); ++color)
      {
        // a shallow copy: writing it changes the map of mf
        const auto local_to_global = mf.get_data(color).local_to_global;
        const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), local_to_global);
        for (std::size_t i = 0; i < host.extent(0); ++i)
          for (std::size_t cell = 0; cell < host.extent(1); ++cell)
            {
              const types::global_dof_index index = host(i, cell);
              if (Copy::Portable::internal::is_constrained_dof_index(index))
                continue;
              const types::global_dof_index global =
                partitioner ? partitioner->local_to_global(index) : index;
              const types::global_dof_index master = get_periodic_master(global);
              if (master != global)
                host(i, cell) = partitioner ? partitioner->global_to_local(master) : master;
            }
        Kokkos::deep_copy(local_to_global, host);
      }
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult(
    VectorType       &dst,
    const VectorType &src) const
  {
    vmult_batched(dst, src);
  }




  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::launch_color(
    const unsigned int          color,
    const DeviceVector<number> &src,
    const DeviceVector<number> &dst) const
  {
    namespace batched = Copy::Portable::internal::batched;

    if (colored_graph[color].size() == 0)
      return;

    MemorySpace::Default::kokkos_space::execution_space exec;

    const unsigned int n_dof_handler = 1;
    Kokkos::Array<BatchedPrecomputedData, n_max_dof_handlers> colored_data;
    colored_data[0] = cell_data.colors[color];

    const int batch_size = batched::compute_batch_size<dim, number>(
      BatchedLocalOperator::n_q_points, n_dof_handler, colored_data, requested_batch_size);

    const batched::ApplyKernel<dim, number, BatchedLocalOperator> apply_kernel{
      BatchedLocalOperator(material), n_dof_handler, colored_data, batch_size, src, dst};

    Kokkos::parallel_for("ElasticityOperator color " + std::to_string(color),
                         batched::make_team_policy<dim, number>(exec,
                                                                apply_kernel,
                                                                BatchedLocalOperator::n_q_points,
                                                                batch_size,
                                                                n_dof_handler,
                                                                colored_data),
                         apply_kernel);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::set_constrained_values(
    const number value,
    VectorType  &dst) const
  {
    internal::set_values(constrained_dofs, value, dst.get_values());
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::copy_constrained_values(
    const VectorType &src,
    VectorType       &dst) const
  {
    internal::copy_values(constrained_dofs, src.get_values(), dst.get_values());
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  template <typename MatrixAccess>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::add_linearized_matrix(
    const MatrixAccess &matrix) const
  {
    using LocalOperator = LocalElasticityMatrixOperator<dim,
                                                        fe_degree,
                                                        n_q_points_1d,
                                                        number,
                                                        Material,
                                                        BatchedFEEvaluation,
                                                        MatrixAccess>;
    AssertThrow(!linearization_from_solution,
                ExcMessage(
                  "add_linearized_matrix() reads the stored data: not at storage level 0."));
    AssertThrow(!has_hanging_nodes,
                ExcMessage("add_linearized_matrix() does not support hanging nodes."));
    AssertThrow(
      n_linearization_components == 0 || linearization_data.values.extent(0) == n_q_points_total,
      ExcMessage("add_linearized_matrix() needs evaluate_residual_and_linearize() first"));

    // the cell loop wants a source and a destination
    VectorType unused_src, unused_dst;
    initialize_dof_vector(unused_src);
    initialize_dof_vector(unused_dst);
    Copy::Portable::internal::batched::cell_loop(cell_data,
                                                 LocalOperator(material,
                                                               linearization_data,
                                                               matrix),
                                                 unused_src,
                                                 unused_dst,
                                                 requested_batch_size);
    Kokkos::fence();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::set_macroscopic_gradient(
    const Tensor<2, dim> &H)
  {
    static_assert(HasMacroscopicGradient<Material>::value, "needs an AffineGradientMaterial");
    material.H = H;
    if constexpr (has_benchmark_kernel)
      {
        for (auto &kernel : benchmark_kernels)
          kernel.set_stress(benchmark_stress());
        for (auto &kernel : bk3_kernels)
          kernel.set_stress(benchmark_stress());
        for (auto &kernel : portable_kernels)
          kernel.set_stress(benchmark_stress());
      }
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  std::array<double, dim * dim + 2>
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::integrate_stress(
    const VectorType &u) const
  {
    using LocalOperator           = LocalElasticityStressSumOperator<dim,
                                                           fe_degree,
                                                           n_q_points_1d,
                                                           number,
                                                           Material,
                                                           BatchedFEEvaluation>;
    constexpr unsigned int n_sums = LocalOperator::n_sums;

    const std::size_t                     n_cells = n_q_points_total / LocalOperator::n_q_points;
    const typename LocalOperator::SumView sums("ElasticityOperator stress sums", n_cells);

    // the cell loop wants a destination
    VectorType unused;
    initialize_dof_vector(unused);
    Copy::Portable::internal::batched::cell_loop(
      cell_data, LocalOperator(material, sums), u, unused, requested_batch_size);
    Kokkos::fence();

    std::array<double, n_sums> result;
    for (unsigned int k = 0; k < n_sums; ++k)
      {
        double sum = 0.;
        Kokkos::parallel_reduce(
          "ElasticityOperator stress sum",
          Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(0, n_cells),
          KOKKOS_LAMBDA(const std::size_t cell, double &local) { local += sums(cell, k); },
          sum);
        result[k] = sum;
      }
    for (double &value : result)
      value = Utilities::MPI::sum(value, dof_handler->get_mpi_communicator());
    return result;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::interpolate_linear_field(
    VectorType           &dst,
    const Point<dim>     &origin,
    const Tensor<1, dim> &slope) const
  {
    using MemorySpaceType                = MemorySpace::Default::kokkos_space;
    constexpr unsigned int n_1d          = fe_degree + 1;
    constexpr unsigned int n_scalar_dofs = Utilities::pow(n_1d, dim);
    constexpr unsigned int n_vertices    = GeometryInfo<dim>::vertices_per_cell;

    // the nodes of FE_Q in 1d
    const QGaussLobatto<1>                  nodes_1d(n_1d);
    Kokkos::View<double *, MemorySpaceType> nodes("ElasticityOperator nodes", n_1d);
    {
      const auto host = Kokkos::create_mirror_view(nodes);
      for (unsigned int i = 0; i < n_1d; ++i)
        host(i) = nodes_1d.point(i)[0];
      Kokkos::deep_copy(nodes, host);
    }
    Kokkos::Array<double, dim> x0, factor;
    for (unsigned int d = 0; d < dim; ++d)
      {
        x0[d]     = origin[d];
        factor[d] = slope[d];
      }

    // the kernel neither follows manifolds nor the hanging-node interpolation
    // of the matrix-free DoF indices
    bool flat = true;
    for (unsigned int color = 0; color < colored_graph.size(); ++color)
      for (const auto &cell : colored_graph[color])
        {
          flat = flat && cell->manifold_id() == numbers::flat_manifold_id;
          for (const unsigned int f : cell->face_indices())
            flat = flat && cell->face(f)->manifold_id() == numbers::flat_manifold_id;
          for (const unsigned int l : cell->line_indices())
            flat = flat && cell->line(l)->manifold_id() == numbers::flat_manifold_id;
        }
    const MPI_Comm comm = dof_handler->get_mpi_communicator();
    AssertThrow(Utilities::MPI::min(flat ? 1u : 0u, comm) == 1u,
                ExcMessage("interpolate_linear_field() needs cells without manifolds."));
    AssertThrow(!has_hanging_nodes,
                ExcMessage("interpolate_linear_field() does not support hanging nodes."));

    dst = 0.;
    const DeviceVector<number> values(dst.get_values(), dst.locally_owned_size());
    const unsigned int         n_owned = dst.locally_owned_size();
    for (unsigned int color = 0; color < colored_graph.size(); ++color)
      {
        const auto        &data    = cell_data.colors[color];
        const unsigned int n_cells = data.n_cells;
        if (n_cells == 0)
          continue;
        AssertDimension(n_cells, colored_graph[color].size());

        Kokkos::View<double **, MemorySpaceType> vertices("ElasticityOperator vertices",
                                                          n_cells,
                                                          n_vertices * dim);
        {
          const auto host = Kokkos::create_mirror_view(vertices);
          for (unsigned int cell = 0; cell < n_cells; ++cell)
            {
              for (unsigned int v = 0; v < n_vertices; ++v)
                for (unsigned int d = 0; d < dim; ++d)
                  host(cell, v * dim + d) = colored_graph[color][cell]->vertex(v)[d];
            }
          Kokkos::deep_copy(vertices, host);
        }

        const auto indices = data.dof_indices;
        Kokkos::parallel_for(
          "ElasticityOperator linear field",
          Kokkos::RangePolicy<MemorySpaceType::execution_space>(0,
                                                                static_cast<std::size_t>(n_cells) *
                                                                  n_scalar_dofs),
          KOKKOS_LAMBDA(const std::size_t t) {
            const unsigned int cell = t / n_scalar_dofs;
            const unsigned int i    = t % n_scalar_dofs;

            // the reference coordinates of node i, lexicographic
            double       xi[dim];
            unsigned int rest = i;
            for (unsigned int d = 0; d < dim; ++d)
              {
                xi[d] = nodes(rest % n_1d);
                rest /= n_1d;
              }

            double x[dim];
            for (unsigned int d = 0; d < dim; ++d)
              x[d] = 0.;
            for (unsigned int v = 0; v < n_vertices; ++v)
              {
                double weight = 1.;
                for (unsigned int d = 0; d < dim; ++d)
                  weight *= ((v >> d) & 1u) ? xi[d] : 1. - xi[d];
                for (unsigned int d = 0; d < dim; ++d)
                  x[d] += weight * vertices(cell, v * dim + d);
              }

            // cells sharing a node write the same value
            for (unsigned int c = 0; c < dim; ++c)
              {
                const unsigned int index = indices(i + n_scalar_dofs * c, cell);
                // n_owned < numbers::invalid_unsigned_int
                if (index < n_owned)
                  values(index) = static_cast<number>(factor[c] * (x[c] - x0[c]));
              }
          });
      }
    set_constrained_values(number(0.), dst);
    Kokkos::fence();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_batched(
    VectorType       &dst,
    const VectorType &src) const
  {
    dst = 0.;

    Copy::Portable::internal::batched::cell_loop(
      cell_data, BatchedLocalOperator(material), src, dst, requested_batch_size);

    copy_constrained_values(src, dst);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_benchmark(
    VectorType       &dst,
    const VectorType &src) const
  {
    kernel_vmult<KernelKind::benchmark>(dst, src);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_bk3(
    VectorType       &dst,
    const VectorType &src) const
  {
    kernel_vmult<KernelKind::bk3>(dst, src);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_portable(
    VectorType       &dst,
    const VectorType &src) const
  {
    kernel_vmult<KernelKind::portable>(dst, src);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  template <typename ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::KernelKind
              kind>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::kernel_vmult(
    VectorType       &dst,
    const VectorType &src) const
  {
    static_assert(has_benchmark_kernel, "vmult_benchmark() needs dim == 3");
    AssertThrow(!has_hanging_nodes, ExcMessage("vmult_benchmark() does not support hanging nodes"));

    if (benchmark_geometry.empty())
      for (unsigned int color = 0; color < benchmark_kernels.size(); ++color)
        // both kernels read G of their padded last batch
        benchmark_geometry.push_back(internal::benchmark_geometry<dim, number, n_q_points_1d>(
          cell_data.colors[color],
          std::max(benchmark_kernels[color].n_elements_padded(),
                   bk3_kernels[color].n_elements_padded())));

    dst = 0.;
    src.update_ghost_values();

    for (unsigned int color = 0; color < benchmark_kernels.size(); ++color)
      {
        const auto &data = cell_data.colors[color];
        if (data.n_cells == 0)
          continue;

        const internal::BenchmarkGlobalAccess<number, fe_degree + 1> access{
          data.dof_indices, src.get_values(), dst.get_values(), data.n_cells, data.use_coloring};
        if constexpr (kind == KernelKind::bk3)
          bk3_kernels[color].apply(benchmark_geometry[color],
                                   access,
                                   bk3_kernels[color].default_n_teams());
        else if constexpr (kind == KernelKind::portable)
          portable_kernels[color].apply(benchmark_geometry[color],
                                        access,
                                        portable_kernels[color].default_n_teams());
        else
          benchmark_kernels[color].apply(benchmark_geometry[color],
                                         access,
                                         benchmark_kernels[color].n_batches());
      }
    Kokkos::fence();

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();

    copy_constrained_values(src, dst);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_fused(
    VectorType       &dst,
    const VectorType &src) const
  {
    dst = 0.;

    Copy::Portable::internal::batched::cell_loop(
      cell_data, FusedLocalOperator(material), src, dst, requested_batch_size);

    copy_constrained_values(src, dst);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::evaluate_residual(
    VectorType       &residual,
    const VectorType &u) const
  {
    vmult_batched(residual, u);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::evaluate_residual_fused(
    VectorType       &residual,
    const VectorType &u) const
  {
    vmult_fused(residual, u);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::
    evaluate_residual_and_linearize(VectorType &residual, const VectorType &u)
  {
    residual_and_store<false>(residual, u);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::
    evaluate_residual_and_linearize_fused(VectorType &residual, const VectorType &u)
  {
    residual_and_store<true>(residual, u);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_linearized(
    VectorType       &dst,
    const VectorType &src,
    const VectorType &u) const
  {
    if constexpr (linearization_from_solution)
      {
        linearized_vmult_recompute<false>(dst, src, u);
      }
    else
      {
        linearized_vmult<false>(dst, src);
      }
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_linearized_fused(
    VectorType       &dst,
    const VectorType &src,
    const VectorType &u) const
  {
    if constexpr (linearization_from_solution)
      {
        linearized_vmult_recompute<true>(dst, src, u);
      }
    else
      {
        linearized_vmult<true>(dst, src);
      }
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  template <bool fused>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::residual_and_store(
    VectorType       &residual,
    const VectorType &u)
  {
    if (n_linearization_components > 0 && linearization_data.values.extent(0) != n_q_points_total)
      linearization_data.values =
        typename decltype(linearization_data)::ViewType("ElasticityOperator linearization data",
                                                        n_q_points_total);

    residual = 0.;

    Copy::Portable::internal::batched::cell_loop(
      cell_data,
      LinearizationLocalOperator<fused, false>(material, linearization_data),
      u,
      residual,
      requested_batch_size);

    copy_constrained_values(u, residual);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  template <bool fused>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::linearized_vmult(
    VectorType       &dst,
    const VectorType &src) const
  {
    AssertThrow(n_linearization_components == 0 ||
                  linearization_data.values.extent(0) == n_q_points_total,
                ExcMessage("vmult_linearized() needs evaluate_residual_and_linearize() first"));

    dst = 0.;

    Copy::Portable::internal::batched::cell_loop(
      cell_data,
      LinearizationLocalOperator<fused, true>(material, linearization_data),
      src,
      dst,
      requested_batch_size);

    copy_constrained_values(src, dst);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  template <bool fused>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::linearized_vmult_recompute(
    VectorType       &dst,
    const VectorType &src,
    const VectorType &u) const
  {
    namespace batched = Copy::Portable::internal::batched;
    using LocalOperator =
      LocalElasticityLinearizedRecomputeOperator<dim,
                                                 fe_degree,
                                                 n_q_points_1d,
                                                 number,
                                                 Material,
                                                 BatchedFEEvaluation,
                                                 fused>;

    AssertDimension(u.size(), src.size());

    // before src: src and u may be the same vector
    const bool u_has_ghosts = u.has_ghost_elements();

    dst = 0.;
    src.update_ghost_values();
    if (!u_has_ghosts)
      u.update_ghost_values();

    const DeviceVector<number> src_device(src.get_values(), mpi_local_size(src));
    const DeviceVector<number> dst_device(dst.get_values(), mpi_local_size(dst));
    const DeviceVector<number> u_device(u.get_values(), mpi_local_size(u));

    MemorySpace::Default::kokkos_space::execution_space exec;

    // dof handler 1: the same data as 0, for u
    const unsigned int n_dof_handler = 2;
    for (unsigned int color = 0; color < colored_graph.size(); ++color)
      {
        if (colored_graph[color].size() == 0)
          continue;

        Kokkos::Array<BatchedPrecomputedData, n_max_dof_handlers> colored_data;
        colored_data[0] = cell_data.colors[color];
        colored_data[1] = colored_data[0];

        const int batch_size = batched::compute_batch_size<dim, number>(
          LocalOperator::n_q_points, n_dof_handler, colored_data, requested_batch_size);

        const batched::ApplyKernel<dim, number, LocalOperator> apply_kernel{
          LocalOperator(material, u_device),
          n_dof_handler,
          colored_data,
          batch_size,
          src_device,
          dst_device};

        Kokkos::parallel_for("ElasticityOperator linearized recompute color " +
                               std::to_string(color),
                             batched::make_team_policy<dim, number>(exec,
                                                                    apply_kernel,
                                                                    LocalOperator::n_q_points,
                                                                    batch_size,
                                                                    n_dof_handler,
                                                                    colored_data),
                             apply_kernel);
      }
    Kokkos::fence();

    dst.compress(VectorOperation::add);
    src.zero_out_ghost_values();
    if (!u_has_ghosts)
      u.zero_out_ghost_values();

    copy_constrained_values(src, dst);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::vmult_dummy(
    VectorType       &dst,
    const VectorType &src,
    const bool        ghost_exchange_on,
    const bool        computation_on) const
  {
    dst = 0.;

    const DeviceVector<number> src_device(src.get_values(), mpi_local_size(src));
    const DeviceVector<number> dst_device(dst.get_values(), mpi_local_size(dst));

    const unsigned int n_colors = colored_graph.size();

    if (cell_data.overlap_communication_computation)
      {
        if (ghost_exchange_on)
          src.update_ghost_values_start(0);

        // colors 0 and 2 touch no ghost DoFs
        if (computation_on && n_colors > 0)
          launch_color(0, src_device, dst_device);

        if (ghost_exchange_on)
          src.update_ghost_values_finish();

        if (computation_on && n_colors > 1)
          launch_color(1, src_device, dst_device);

        // no MPI communication of dst before the kernels are done
        Kokkos::fence();

        if (ghost_exchange_on)
          dst.compress_start(0, VectorOperation::add);
        if (computation_on && n_colors > 2)
          launch_color(2, src_device, dst_device);
        if (ghost_exchange_on)
          dst.compress_finish(VectorOperation::add);
      }
    else
      {
        if (ghost_exchange_on)
          src.update_ghost_values();

        if (computation_on)
          for (unsigned int color = 0; color < n_colors; ++color)
            launch_color(color, src_device, dst_device);

        Kokkos::fence();

        if (ghost_exchange_on)
          dst.compress(VectorOperation::add);
      }

    Kokkos::fence();

    if (ghost_exchange_on)
      src.zero_out_ghost_values();

    copy_constrained_values(src, dst);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::Tvmult(
    VectorType       &dst,
    const VectorType &src) const
  {
    // symmetric for a hyperelastic material
    vmult(dst, src);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::initialize_dof_vector(
    VectorType &vec) const
  {
    if (cell_data.partitioner)
      vec.reinit(cell_data.partitioner);
    else
      vec.reinit(dof_handler->n_dofs());
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::compute_linearized_diagonal(
    VectorType       &diagonal,
    const VectorType &u) const
  {
    if (matrix_free == nullptr)
      linearized_diagonal_kernel(diagonal, u);
    else
      compute_linearized_diagonal_dealii(diagonal, u);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::
    compute_linearized_diagonal_dealii(VectorType &diagonal, const VectorType &u) const
  {
    initialize_dof_vector(diagonal);

    if constexpr (linearization_from_solution)
      {
        // the base material's data at u, for this call only
        using BaseMaterial = typename Material::BaseMaterial;
        using StoreOperator =
          LocalElasticityLinearizationOperator<dim,
                                               fe_degree,
                                               n_q_points_1d,
                                               number,
                                               BaseMaterial,
                                               BatchedFEEvaluation,
                                               false,
                                               false>;
        typename StoreOperator::StoredData data;
        if constexpr (StoreOperator::StoredData::n_components > 0)
          {
            data.values = typename StoreOperator::StoredData::ViewType(
              "ElasticityOperator diagonal linearization data", n_q_points_total);
          }
        VectorType residual;
        initialize_dof_vector(residual);
        Copy::Portable::internal::batched::cell_loop(
          cell_data, StoreOperator(material, data), u, residual, requested_batch_size);

        const ElasticityLinearizedOperatorQuad<dim, fe_degree, n_q_points_1d, number, BaseMaterial>
          operator_quad(material, data);
        MatrixFreeTools::compute_diagonal<dim, fe_degree, n_q_points_1d, dim, number>(
          *matrix_free,
          diagonal,
          operator_quad,
          EvaluationFlags::gradients,
          EvaluationFlags::gradients);
      }
    else
      {
        AssertThrow(n_linearization_components == 0 ||
                      linearization_data.values.extent(0) == n_q_points_total,
                    ExcMessage("compute_linearized_diagonal() needs "
                               "evaluate_residual_and_linearize() first"));

        const ElasticityLinearizedOperatorQuad<dim, fe_degree, n_q_points_1d, number, Material>
          operator_quad(material, linearization_data);
        MatrixFreeTools::compute_diagonal<dim, fe_degree, n_q_points_1d, dim, number>(
          *matrix_free,
          diagonal,
          operator_quad,
          EvaluationFlags::gradients,
          EvaluationFlags::gradients);
      }
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::linearized_diagonal_kernel(
    VectorType       &diagonal,
    const VectorType &u) const
  {
    namespace batched   = Copy::Portable::internal::batched;
    using LocalOperator = LocalElasticityDiagonalOperator<dim,
                                                          fe_degree,
                                                          n_q_points_1d,
                                                          number,
                                                          Material,
                                                          BatchedFEEvaluation>;
    using Kernel        = DiagonalKernel<dim, number, LocalOperator>;

    AssertThrow(linearization_from_solution || n_linearization_components == 0 ||
                  linearization_data.values.extent(0) == n_q_points_total,
                ExcMessage(
                  "compute_linearized_diagonal() needs evaluate_residual_and_linearize() first"));

    initialize_dof_vector(diagonal);

    const bool u_has_ghosts = u.has_ghost_elements();
    if (linearization_from_solution && !u_has_ghosts)
      u.update_ghost_values();

    const DeviceVector<number> dst_device(diagonal.get_values(), mpi_local_size(diagonal));
    const DeviceVector<number> u_device(u.get_values(), mpi_local_size(u));

    MemorySpace::Default::kokkos_space::execution_space exec;
    const std::size_t                                   scratch_size_max =
      Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::scratch_size_max(0);

    for (unsigned int color = 0; color < colored_graph.size(); ++color)
      {
        if (colored_graph[color].size() == 0)
          continue;

        typename Kernel::PrecomputedArray colored_data;
        colored_data[0] = cell_data.colors[color];
        colored_data[1] = colored_data[0];

        int batch_size = batched::compute_batch_size<dim, number>(LocalOperator::n_q_points,
                                                                  Kernel::n_dof_handler,
                                                                  colored_data,
                                                                  requested_batch_size);
        while (batch_size > 1 && Kernel::shmem_size(colored_data, batch_size) > scratch_size_max)
          --batch_size;

        const Kernel kernel{LocalOperator(material, linearization_data, u_device),
                            colored_data,
                            batch_size,
                            dst_device};

        auto policy = batched::make_team_policy<dim, number>(
          exec, kernel, LocalOperator::n_q_points, batch_size, Kernel::n_dof_handler, colored_data);
        policy.set_scratch_size(0, Kokkos::PerTeam(Kernel::shmem_size(colored_data, batch_size)));

        Kokkos::parallel_for(
          "ElasticityOperator linearized diagonal color " + std::to_string(color), policy, kernel);
      }
    Kokkos::fence();

    diagonal.compress(VectorOperation::add);
    if (linearization_from_solution && !u_has_ghosts)
      u.zero_out_ghost_values();

    set_constrained_values(number(1.), diagonal);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  void
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::compute_diagonal()
  {
    inverse_diagonal_entries     = std::make_shared<DiagonalMatrix<VectorType>>();
    VectorType &inverse_diagonal = inverse_diagonal_entries->get_vector();
    initialize_dof_vector(inverse_diagonal);

    // the linear material: no linearization data, u is not read
    if constexpr (is_linear_material)
      compute_linearized_diagonal(inverse_diagonal, inverse_diagonal);
    else
      AssertThrow(false,
                  ExcMessage("compute_diagonal() is for the linear material, "
                             "see compute_linearized_diagonal()"));

    number *raw_diagonal = inverse_diagonal.get_values();

    Kokkos::parallel_for(
      "ElasticityOperator invert diagonal",
      Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(
        0, inverse_diagonal.locally_owned_size()),
      KOKKOS_LAMBDA(const int i) {
        Assert(raw_diagonal[i] > 0.,
               ExcMessage("No diagonal entry in a positive definite operator "
                          "should be zero"));
        raw_diagonal[i] = 1. / raw_diagonal[i];
      });
    Kokkos::fence();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  std::shared_ptr<DiagonalMatrix<
    typename ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::VectorType>>
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::get_matrix_diagonal_inverse()
    const
  {
    return inverse_diagonal_entries;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  types::global_dof_index
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::m() const
  {
    const auto &partitioner = cell_data.partitioner;
    return partitioner ? partitioner->size() : dof_handler->n_dofs();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  types::global_dof_index
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::n() const
  {
    return m();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  number
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::el(
    const types::global_dof_index row,
    const types::global_dof_index col) const
  {
    (void)col;
    Assert(row == col, ExcNotImplemented());
    Assert(inverse_diagonal_entries.get() != nullptr && inverse_diagonal_entries->m() > 0,
           ExcNotInitialized());

    return 1.0 / (*inverse_diagonal_entries)(row, row);
  }




  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  const Material &
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::get_material() const
  {
    return material;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  const std::shared_ptr<const Utilities::MPI::Partitioner> &
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::get_vector_partitioner()
    const
  {
    return cell_data.partitioner;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  const DoFHandler<dim> &
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::get_dof_handler() const
  {
    return *dof_handler;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  const typename OperatorInfoBase<dim>::ColoredGraph &
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::get_colored_graph() const
  {
    return colored_graph;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  bool
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::
    use_overlap_communication_computation() const
  {
    return cell_data.overlap_communication_computation;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  types::global_dof_index
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::get_periodic_master(
    const types::global_dof_index dof) const
  {
    const auto it = periodic_masters.find(dof);
    return it == periodic_masters.end() ? dof : it->second;
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  unsigned int
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::cells_per_batch_batched()
    const
  {
    Kokkos::Array<BatchedPrecomputedData, n_max_dof_handlers> colored_data;
    colored_data[0] = cell_data.colors[0];
    return Copy::Portable::internal::batched::compute_batch_size<dim, number>(
      BatchedLocalOperator::n_q_points, 1, colored_data, requested_batch_size);
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  unsigned int
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::cells_per_batch_benchmark()
    const
  {
    return benchmark_kernels.empty() ? 0 : benchmark_kernels[0].elements_per_batch();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  unsigned int
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::cells_per_batch_bk3() const
  {
    return bk3_kernels.empty() ? 0 : bk3_kernels[0].elements_per_batch();
  }



  template <int dim, int fe_degree, typename number, typename Material, int n_q_points_1d>
  unsigned int
  ElasticityOperator<dim, fe_degree, number, Material, n_q_points_1d>::cells_per_batch_portable()
    const
  {
    return portable_kernels.empty() ? 0 : portable_kernels[0].elements_per_batch();
  }

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
