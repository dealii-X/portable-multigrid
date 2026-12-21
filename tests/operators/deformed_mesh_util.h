#ifndef testsuite_deformed_mesh_util_h
#define testsuite_deformed_mesh_util_h

// Shared pieces of the deformed-mesh operator tests: a curved, sheared, non-affine mesh on
// which every entry of the geometry tensor varies per quadrature point, and
// a CPU FEValues reference for the Laplace operator in the Dirichlet
// convention all Portable operators use.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <string>

namespace deformed_mesh_test
{
  using namespace dealii;

  template <typename Number>
  using DeviceVectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

  // Smooth, anisotropic, sheared and non-affine diffeomorphism of the unit
  // cube with an analytic inverse. The coarse hyper_cube is pushed through
  // map_forward() and the manifold is attached, so refinement produces
  // genuinely curved cells for MappingQ(p > 1).
  template <int dim>
  class CurvedShearedManifold : public ChartManifold<dim, dim, dim>
  {
  public:
    static Point<dim>
    map_forward(const Point<dim> &chart_point)
    {
      if constexpr (dim == 2)
        {
          const double xi  = chart_point[0];
          const double eta = chart_point[1];

          const double y = 1.1 * eta;
          const double x = 1.3 * xi + 0.18 * y + 0.15 * std::sin(numbers::PI * eta);
          return Point<dim>(x, y);
        }
      else
        {
          const double xi   = chart_point[0];
          const double eta  = chart_point[1];
          const double zeta = chart_point[2];

          const double z = 0.7 * zeta;
          const double y = 1.1 * eta + 0.12 * std::sin(numbers::PI * zeta);
          const double x =
            2.3 * xi + 0.18 * y + 0.15 * std::sin(numbers::PI * eta) * std::cos(numbers::PI * zeta);
          return Point<dim>(x, y, z);
        }
    }

    static Point<dim>
    map_backward(const Point<dim> &space_point)
    {
      if constexpr (dim == 2)
        {
          const double x = space_point[0];
          const double y = space_point[1];

          const double eta = y / 1.1;
          const double xi  = (x - 0.18 * y - 0.15 * std::sin(numbers::PI * eta)) / 1.3;
          return Point<dim>(xi, eta);
        }
      else
        {
          const double x = space_point[0];
          const double y = space_point[1];
          const double z = space_point[2];

          const double zeta = z / 0.7;
          const double eta  = (y - 0.12 * std::sin(numbers::PI * zeta)) / 1.1;
          const double xi =
            (x - 0.18 * y - 0.15 * std::sin(numbers::PI * eta) * std::cos(numbers::PI * zeta)) /
            2.3;
          return Point<dim>(xi, eta, zeta);
        }
    }

    Point<dim>
    push_forward(const Point<dim> &chart_point) const override
    {
      return map_forward(chart_point);
    }

    Point<dim>
    pull_back(const Point<dim> &space_point) const override
    {
      return map_backward(space_point);
    }

    std::unique_ptr<Manifold<dim, dim>>
    clone() const override
    {
      return std::make_unique<CurvedShearedManifold<dim>>();
    }
  };



  // The unit hyper-cube pushed through the map, with the manifold attached
  // (it must outlive the triangulation) and refined n_refine times.
  template <int dim>
  void
  make_deformed_triangulation(parallel::distributed::Triangulation<dim> &triangulation,
                              const CurvedShearedManifold<dim>          &manifold,
                              const unsigned int                         n_refine)
  {
    GridGenerator::hyper_cube(triangulation, 0., 1.);
    GridTools::transform(&CurvedShearedManifold<dim>::map_forward, triangulation);
    triangulation.set_all_manifold_ids(0);
    triangulation.set_manifold(0, manifold);
    triangulation.refine_global(n_refine);
  }



  // Deterministic, rank-independent fill of the locally owned entries. With
  // `constraints`, the constrained entries are set to zero instead (for
  // operators that read src at constrained DoFs, like the deal.II cell_loop
  // paths); without, they are deliberately nonzero so that the final
  // dst[c] = src[c] copy is exercised.
  template <typename Number>
  void
  fill_source(DeviceVectorType<Number>        &vec,
              const IndexSet                  &locally_owned_dofs,
              const AffineConstraints<Number> *constraints = nullptr)
  {
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = (constraints != nullptr && constraints->is_constrained(i)) ?
                Number(0) :
                static_cast<Number>(std::sin(0.37 * static_cast<double>(i + 1)) +
                                    0.5 * std::cos(0.13 * static_cast<double>(i + 3)));
    vec.import_elements(rw, VectorOperation::insert);
  }



  template <typename Number>
  double
  relative_l2_difference(const DeviceVectorType<Number> &a, const DeviceVectorType<Number> &b)
  {
    DeviceVectorType<Number> diff(a);
    diff -= b;
    const double norm_b = b.l2_norm();
    return norm_b > 0 ? diff.l2_norm() / norm_b : diff.l2_norm();
  }



  // The unit cube with n^3 cells, without the layer n / 2 in z direction, and
  // with colorized faces. The two slabs are connected only by periodicity, and
  // the cells of the upper one are numbered from another corner, in one of the
  // 24 ways: its upper face is rotated or mirrored against the lower face of
  // the cube, as between the parts of unstructured meshes.
  inline void
  make_rotated_slabs(Triangulation<3>  &triangulation,
                     const unsigned int n,
                     const unsigned int rotation)
  {
    AssertIndexRange(rotation, 24);
    AssertThrow(n >= 3, ExcNotImplemented());
    Triangulation<3> cube;
    GridGenerator::subdivided_hyper_cube(cube, n, 0., 1.);

    // cyclic shift of the axes, and flips; an odd number of flips together
    // with the exchange of two axes
    const unsigned int shift = rotation % 3, flips = rotation / 3;
    const bool         exchange = (flips == 1 || flips == 2 || flips == 4 || flips == 7);

    std::vector<CellData<3>> cells;
    for (const auto &cell : cube.active_cell_iterators())
      {
        const unsigned int layer = static_cast<unsigned int>(cell->center()[2] * n);
        if (layer == n / 2)
          continue;
        CellData<3> data;
        for (unsigned int v = 0; v < 8; ++v)
          {
            unsigned int w = 0;
            for (unsigned int d = 0; d < 3; ++d)
              {
                const unsigned int e = (exchange && d < 2) ? 1 - d : d;
                w |= ((v >> ((e + shift) % 3)) & 1) << d;
              }
            data.vertices[v] = cell->vertex_index(layer > n / 2 ? (w ^ flips) : v);
          }
        cells.push_back(data);
      }
    std::vector<Point<3>> vertices = cube.get_vertices();
    SubCellData           no_faces;
    GridTools::delete_unused_vertices(vertices, cells, no_faces);
    triangulation.create_triangulation(vertices, cells, no_faces);

    for (const auto &face : triangulation.active_face_iterators())
      if (face->at_boundary())
        {
          face->set_boundary_id(6);
          for (unsigned int d = 0; d < 3; ++d)
            for (unsigned int side = 0; side < 2; ++side)
              if (std::abs(face->center()[d] - side) < 1e-12)
                face->set_boundary_id(2 * d + side);
        }
  }



  // the cells behind a periodic face become ghost cells: all directions of an
  // unrefined box with colorized faces
  template <int dim>
  void
  add_periodicity(parallel::distributed::Triangulation<dim> &triangulation)
  {
    std::vector<GridTools::PeriodicFacePair<typename Triangulation<dim>::cell_iterator>> pairs;
    for (unsigned int d = 0; d < dim; ++d)
      GridTools::collect_periodic_faces(triangulation, 2 * d, 2 * d + 1, d, pairs);
    triangulation.add_periodicity(pairs);
  }



  // homogeneous constraints of the owned DoFs of all ranks, on every rank
  template <typename Number>
  AffineConstraints<double>
  gather_constraints(const AffineConstraints<Number> &constraints, const IndexSet &owned)
  {
    using Entries = std::vector<std::pair<types::global_dof_index, double>>;
    std::vector<std::pair<types::global_dof_index, Entries>> lines;
    for (const auto &line : constraints.get_lines())
      if (owned.is_element(line.index))
        {
          Entries entries;
          for (const auto &[i, weight] : line.entries)
            entries.emplace_back(i, weight);
          lines.emplace_back(line.index, entries);
        }

    const IndexSet            all = complete_index_set(owned.size());
    AffineConstraints<double> result(all, all);
    for (const auto &rank_lines : Utilities::MPI::all_gather(MPI_COMM_WORLD, lines))
      for (const auto &[i, entries] : rank_lines)
        result.add_constraint(i, entries);
    result.close();
    return result;
  }



  // CPU reference for the Laplace operator (component-wise for vector-valued
  // elements): dst = A src and diag = diag(A), assembled cell by cell with
  // FEValues in double, in the Dirichlet convention of the Portable
  // operators: constrained src entries are read as zero, constrained rows are
  // not accumulated, and afterwards dst[c] = src[c] and diag[c] = 1 on every
  // constrained DoF c.
  template <int dim, typename Number>
  void
  reference_laplace(const Mapping<dim>              &mapping,
                    const DoFHandler<dim>           &dof_handler,
                    const AffineConstraints<Number> &constraints,
                    const unsigned int               n_q_points_1d,
                    const IndexSet                  &locally_owned_dofs,
                    const IndexSet                  &locally_relevant_dofs,
                    const MPI_Comm                   mpi_communicator,
                    const DeviceVectorType<Number>  &src_device,
                    DeviceVectorType<Number>        &dst_device,
                    DeviceVectorType<Number>        &diag_device)
  {
    using HostVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

    HostVector src_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    {
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(src_device, VectorOperation::insert);
      for (const auto i : locally_owned_dofs)
        src_host(i) = rw(i);
    }
    src_host.update_ghost_values();

    HostVector dst_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    HostVector diag_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

    const FiniteElement<dim> &fe = dof_handler.get_fe();
    const QGauss<dim>         quadrature(n_q_points_1d);
    FEValues<dim> fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);

    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    const unsigned int n_q_points    = quadrature.size();
    const unsigned int n_components  = fe.n_components();

    FullMatrix<double>                   cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double>                       x_local(dofs_per_cell), y_local(dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    std::vector<Tensor<1, dim>>          grads(dofs_per_cell * n_components);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe_values.reinit(cell);
          cell_matrix = 0.;

          for (unsigned int q = 0; q < n_q_points; ++q)
            {
              // gradients gathered once per point (shape_grad_component() is slow in Debug)
              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                for (unsigned int c = 0; c < n_components; ++c)
                  grads[i * n_components + c] = fe_values.shape_grad_component(i, q, c);

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                for (unsigned int j = 0; j < dofs_per_cell; ++j)
                  {
                    double grad_i_dot_grad_j = 0.;
                    for (unsigned int c = 0; c < n_components; ++c)
                      grad_i_dot_grad_j +=
                        grads[i * n_components + c] * grads[j * n_components + c];
                    cell_matrix(i, j) += grad_i_dot_grad_j * fe_values.JxW(q);
                  }
            }

          cell->get_dof_indices(local_dof_indices);

          for (unsigned int j = 0; j < dofs_per_cell; ++j)
            x_local(j) = constraints.is_constrained(local_dof_indices[j]) ?
                           0. :
                           src_host(local_dof_indices[j]);

          cell_matrix.vmult(y_local, x_local);

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            if (!constraints.is_constrained(local_dof_indices[i]))
              {
                dst_host(local_dof_indices[i]) += y_local(i);
                diag_host(local_dof_indices[i]) += cell_matrix(i, i);
              }
        }

    dst_host.compress(VectorOperation::add);
    diag_host.compress(VectorOperation::add);

    for (const auto i : locally_owned_dofs)
      if (constraints.is_constrained(i))
        {
          dst_host(i)  = src_host(i);
          diag_host(i) = 1.;
        }

    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(dst_host(i));
    dst_device.import_elements(rw, VectorOperation::insert);

    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(diag_host(i));
    diag_device.import_elements(rw, VectorOperation::insert);
  }



  // CPU reference for linear elasticity, lambda (div u, div v) + 2 mu
  // (eps(u), eps(v)): dst = A src and diag = diag(A), with FEValues in double
  // and the Dirichlet convention of reference_laplace().
  template <int dim, typename Number>
  void
  reference_elasticity(const Mapping<dim>              &mapping,
                       const DoFHandler<dim>           &dof_handler,
                       const AffineConstraints<Number> &constraints,
                       const unsigned int               n_q_points_1d,
                       const double                     lambda,
                       const double                     mu,
                       const IndexSet                  &locally_owned_dofs,
                       const IndexSet                  &locally_relevant_dofs,
                       const MPI_Comm                   mpi_communicator,
                       const DeviceVectorType<Number>  &src_device,
                       DeviceVectorType<Number>        &dst_device,
                       DeviceVectorType<Number>        &diag_device)
  {
    using HostVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

    HostVector src_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    {
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(src_device, VectorOperation::insert);
      for (const auto i : locally_owned_dofs)
        src_host(i) = rw(i);
    }
    src_host.update_ghost_values();

    HostVector dst_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    HostVector diag_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

    const FiniteElement<dim> &fe = dof_handler.get_fe();
    AssertDimension(fe.n_components(), dim);
    const QGauss<dim> quadrature(n_q_points_1d);
    FEValues<dim>     fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);

    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

    FullMatrix<double>                   cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double>                       x_local(dofs_per_cell), y_local(dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    std::vector<Tensor<2, dim>>          grads(dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe_values.reinit(cell);
          cell_matrix = 0.;

          for (const unsigned int q : fe_values.quadrature_point_indices())
            {
              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                for (unsigned int c = 0; c < dim; ++c)
                  grads[i][c] = fe_values.shape_grad_component(i, q, c);

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                for (unsigned int j = 0; j < dofs_per_cell; ++j)
                  cell_matrix(i, j) +=
                    (lambda * trace(grads[i]) * trace(grads[j]) +
                     2. * mu * scalar_product(symmetrize(grads[i]), symmetrize(grads[j]))) *
                    fe_values.JxW(q);
            }

          cell->get_dof_indices(local_dof_indices);

          for (unsigned int j = 0; j < dofs_per_cell; ++j)
            x_local(j) = constraints.is_constrained(local_dof_indices[j]) ?
                           0. :
                           src_host(local_dof_indices[j]);

          cell_matrix.vmult(y_local, x_local);

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            if (!constraints.is_constrained(local_dof_indices[i]))
              {
                dst_host(local_dof_indices[i]) += y_local(i);
                diag_host(local_dof_indices[i]) += cell_matrix(i, i);
              }
        }

    dst_host.compress(VectorOperation::add);
    diag_host.compress(VectorOperation::add);

    for (const auto i : locally_owned_dofs)
      if (constraints.is_constrained(i))
        {
          dst_host(i)  = src_host(i);
          diag_host(i) = 1.;
        }

    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(dst_host(i));
    dst_device.import_elements(rw, VectorOperation::insert);

    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(diag_host(i));
    diag_device.import_elements(rw, VectorOperation::insert);
  }



  // CPU reference for the hyperelastic residual R(u)_i = (grad phi_i, P)
  // with the first Piola-Kirchhoff stress P = first_piola(grad u):
  // dst = R(src), with FEValues in double and the Dirichlet convention of
  // reference_laplace().
  template <int dim, typename Number>
  void
  reference_hyperelastic_residual(
    const Mapping<dim>                                          &mapping,
    const DoFHandler<dim>                                       &dof_handler,
    const AffineConstraints<Number>                             &constraints,
    const unsigned int                                           n_q_points_1d,
    const std::function<Tensor<2, dim>(const Tensor<2, dim> &)> &first_piola,
    const IndexSet                                              &locally_owned_dofs,
    const IndexSet                                              &locally_relevant_dofs,
    const MPI_Comm                                               mpi_communicator,
    const DeviceVectorType<Number>                              &src_device,
    DeviceVectorType<Number>                                    &dst_device)
  {
    using HostVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

    HostVector src_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    {
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(src_device, VectorOperation::insert);
      for (const auto i : locally_owned_dofs)
        src_host(i) = rw(i);
    }
    src_host.update_ghost_values();

    HostVector dst_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

    const FiniteElement<dim> &fe = dof_handler.get_fe();
    AssertDimension(fe.n_components(), dim);
    const QGauss<dim> quadrature(n_q_points_1d);
    FEValues<dim>     fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);

    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    std::vector<double>                  x_local(dofs_per_cell);
    Vector<double>                       y_local(dofs_per_cell);
    std::vector<Tensor<2, dim>>          grads(dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe_values.reinit(cell);
          cell->get_dof_indices(local_dof_indices);
          for (unsigned int j = 0; j < dofs_per_cell; ++j)
            x_local[j] = constraints.is_constrained(local_dof_indices[j]) ?
                           0. :
                           src_host(local_dof_indices[j]);
          y_local = 0.;

          for (const unsigned int q : fe_values.quadrature_point_indices())
            {
              Tensor<2, dim> grad_u;
              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                {
                  for (unsigned int c = 0; c < dim; ++c)
                    grads[i][c] = fe_values.shape_grad_component(i, q, c);
                  grad_u += x_local[i] * grads[i];
                }

              const Tensor<2, dim> P = first_piola(grad_u);

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                y_local(i) += scalar_product(grads[i], P) * fe_values.JxW(q);
            }

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            if (!constraints.is_constrained(local_dof_indices[i]))
              dst_host(local_dof_indices[i]) += y_local(i);
        }

    dst_host.compress(VectorOperation::add);

    for (const auto i : locally_owned_dofs)
      if (constraints.is_constrained(i))
        dst_host(i) = src_host(i);

    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(dst_host(i));
    dst_device.import_elements(rw, VectorOperation::insert);
  }



  // CPU reference for the Saint Venant-Kirchhoff residual: P = F S with
  // F = I + grad u, E = (F^T F - I) / 2 and S = lambda tr(E) I + 2 mu E
  template <int dim, typename Number>
  void
  reference_svk_residual(const Mapping<dim>              &mapping,
                         const DoFHandler<dim>           &dof_handler,
                         const AffineConstraints<Number> &constraints,
                         const unsigned int               n_q_points_1d,
                         const double                     lambda,
                         const double                     mu,
                         const IndexSet                  &locally_owned_dofs,
                         const IndexSet                  &locally_relevant_dofs,
                         const MPI_Comm                   mpi_communicator,
                         const DeviceVectorType<Number>  &src_device,
                         DeviceVectorType<Number>        &dst_device)
  {
    const auto first_piola = [&](const Tensor<2, dim> &grad_u)
    {
      const Tensor<2, dim> identity = unit_symmetric_tensor<dim>();
      const Tensor<2, dim> F        = identity + grad_u;
      const Tensor<2, dim> E        = 0.5 * (transpose(F) * F - identity);
      const Tensor<2, dim> S        = lambda * trace(E) * identity + 2. * mu * E;
      return Tensor<2, dim>(F * S);
    };
    reference_hyperelastic_residual<dim, Number>(mapping,
                                                 dof_handler,
                                                 constraints,
                                                 n_q_points_1d,
                                                 first_piola,
                                                 locally_owned_dofs,
                                                 locally_relevant_dofs,
                                                 mpi_communicator,
                                                 src_device,
                                                 dst_device);
  }



  // CPU reference for the hyperelastic residual linearized at u, applied to
  // du: (grad v, dP) with dP = linearized_first_piola(grad u, grad du), in the
  // Dirichlet convention of reference_laplace() (dst[c] = du[c]).
  template <int dim, typename Number>
  void
  reference_hyperelastic_linearized(
    const Mapping<dim>              &mapping,
    const DoFHandler<dim>           &dof_handler,
    const AffineConstraints<Number> &constraints,
    const unsigned int               n_q_points_1d,
    const std::function<Tensor<2, dim>(const Tensor<2, dim> &, const Tensor<2, dim> &)>
                                   &linearized_first_piola,
    const IndexSet                 &locally_owned_dofs,
    const IndexSet                 &locally_relevant_dofs,
    const MPI_Comm                  mpi_communicator,
    const DeviceVectorType<Number> &u_device,
    const DeviceVectorType<Number> &du_device,
    DeviceVectorType<Number>       &dst_device)
  {
    using HostVector = LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

    const auto to_host = [&](const DeviceVectorType<Number> &device)
    {
      HostVector host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(device, VectorOperation::insert);
      for (const auto i : locally_owned_dofs)
        host(i) = rw(i);
      host.update_ghost_values();
      return host;
    };
    const HostVector u_host  = to_host(u_device);
    const HostVector du_host = to_host(du_device);

    HostVector dst_host(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

    const FiniteElement<dim> &fe = dof_handler.get_fe();
    AssertDimension(fe.n_components(), dim);
    const QGauss<dim> quadrature(n_q_points_1d);
    FEValues<dim>     fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);

    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    std::vector<double>                  u_local(dofs_per_cell), du_local(dofs_per_cell);
    Vector<double>                       y_local(dofs_per_cell);
    std::vector<Tensor<2, dim>>          grads(dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe_values.reinit(cell);
          cell->get_dof_indices(local_dof_indices);
          for (unsigned int j = 0; j < dofs_per_cell; ++j)
            {
              const bool constrained = constraints.is_constrained(local_dof_indices[j]);
              u_local[j]             = constrained ? 0. : u_host(local_dof_indices[j]);
              du_local[j]            = constrained ? 0. : du_host(local_dof_indices[j]);
            }
          y_local = 0.;

          for (const unsigned int q : fe_values.quadrature_point_indices())
            {
              Tensor<2, dim> grad_u, G;
              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                {
                  for (unsigned int c = 0; c < dim; ++c)
                    grads[i][c] = fe_values.shape_grad_component(i, q, c);
                  grad_u += u_local[i] * grads[i];
                  G += du_local[i] * grads[i];
                }

              const Tensor<2, dim> dP = linearized_first_piola(grad_u, G);

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                y_local(i) += scalar_product(grads[i], dP) * fe_values.JxW(q);
            }

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            if (!constraints.is_constrained(local_dof_indices[i]))
              dst_host(local_dof_indices[i]) += y_local(i);
        }

    dst_host.compress(VectorOperation::add);

    for (const auto i : locally_owned_dofs)
      if (constraints.is_constrained(i))
        dst_host(i) = du_host(i);

    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(dst_host(i));
    dst_device.import_elements(rw, VectorOperation::insert);
  }



  // CPU reference for the Saint Venant-Kirchhoff residual linearized at u:
  // dP = G S + F dS with G = grad du, dS = lambda tr(dE) I + 2 mu dE and
  // dE = (G^T F + F^T G) / 2
  template <int dim, typename Number>
  void
  reference_svk_linearized(const Mapping<dim>              &mapping,
                           const DoFHandler<dim>           &dof_handler,
                           const AffineConstraints<Number> &constraints,
                           const unsigned int               n_q_points_1d,
                           const double                     lambda,
                           const double                     mu,
                           const IndexSet                  &locally_owned_dofs,
                           const IndexSet                  &locally_relevant_dofs,
                           const MPI_Comm                   mpi_communicator,
                           const DeviceVectorType<Number>  &u_device,
                           const DeviceVectorType<Number>  &du_device,
                           DeviceVectorType<Number>        &dst_device)
  {
    const auto linearized_first_piola = [&](const Tensor<2, dim> &grad_u, const Tensor<2, dim> &G)
    {
      const Tensor<2, dim> identity = unit_symmetric_tensor<dim>();
      const Tensor<2, dim> F        = identity + grad_u;
      const Tensor<2, dim> E        = 0.5 * (transpose(F) * F - identity);
      const Tensor<2, dim> S        = lambda * trace(E) * identity + 2. * mu * E;
      const Tensor<2, dim> dE       = 0.5 * (transpose(G) * F + transpose(F) * G);
      const Tensor<2, dim> dS       = lambda * trace(dE) * identity + 2. * mu * dE;
      return Tensor<2, dim>(G * S + F * dS);
    };
    reference_hyperelastic_linearized<dim, Number>(mapping,
                                                   dof_handler,
                                                   constraints,
                                                   n_q_points_1d,
                                                   linearized_first_piola,
                                                   locally_owned_dofs,
                                                   locally_relevant_dofs,
                                                   mpi_communicator,
                                                   u_device,
                                                   du_device,
                                                   dst_device);
  }



  // max_i |1 / inverse_diagonal_i - diag_ref_i| / |diag_ref_i| over the
  // owned DoFs, reduced over the communicator.
  template <typename Number>
  double
  max_relative_diagonal_error(const DeviceVectorType<Number> &inverse_diagonal,
                              const DeviceVectorType<Number> &diag_ref,
                              const IndexSet                 &locally_owned_dofs,
                              const MPI_Comm                  mpi_communicator)
  {
    LinearAlgebra::ReadWriteVector<Number> rw_inv(locally_owned_dofs), rw_ref(locally_owned_dofs);
    rw_inv.import_elements(inverse_diagonal, VectorOperation::insert);
    rw_ref.import_elements(diag_ref, VectorOperation::insert);

    double err = 0.;
    for (const auto i : locally_owned_dofs)
      {
        const double d     = 1. / static_cast<double>(rw_inv(i));
        const double d_ref = static_cast<double>(rw_ref(i));
        err                = std::max(err, std::abs(d - d_ref) / std::abs(d_ref));
      }
    return Utilities::MPI::max(err, mpi_communicator);
  }



  // Right-hand side of a unit load in every component, assembled with
  // FEValues and distributed with the constraints.
  template <int dim, typename Number>
  void
  reference_unit_rhs(const Mapping<dim>              &mapping,
                     const DoFHandler<dim>           &dof_handler,
                     const AffineConstraints<Number> &constraints,
                     const unsigned int               n_q_points_1d,
                     const IndexSet                  &locally_owned_dofs,
                     const IndexSet                  &locally_relevant_dofs,
                     const MPI_Comm                   mpi_communicator,
                     DeviceVectorType<Number>        &rhs_device)
  {
    LinearAlgebra::distributed::Vector<double, MemorySpace::Host> rhs_host(locally_owned_dofs,
                                                                           locally_relevant_dofs,
                                                                           mpi_communicator);

    const FiniteElement<dim> &fe = dof_handler.get_fe();
    const QGauss<dim>         quadrature(n_q_points_1d);
    FEValues<dim>             fe_values(mapping, fe, quadrature, update_values | update_JxW_values);

    AffineConstraints<double> constraints_double;
    constraints_double.copy_from(constraints);

    Vector<double>                       cell_rhs(fe.n_dofs_per_cell());
    std::vector<types::global_dof_index> local_dof_indices(fe.n_dofs_per_cell());

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          fe_values.reinit(cell);
          cell_rhs = 0.;
          for (const unsigned int q : fe_values.quadrature_point_indices())
            for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
              for (unsigned int c = 0; c < fe.n_components(); ++c)
                cell_rhs(i) += fe_values.shape_value_component(i, q, c) * fe_values.JxW(q);
          cell->get_dof_indices(local_dof_indices);
          constraints_double.distribute_local_to_global(cell_rhs, local_dof_indices, rhs_host);
        }
    rhs_host.compress(VectorOperation::add);

    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = static_cast<Number>(rhs_host(i));
    rhs_device.import_elements(rw, VectorOperation::insert);
  }



  // One deallog line per compared variant: OK below the tolerance,
  // otherwise the error, so that the output only changes on a failure.
  inline void
  report(const std::string &name, const double err, const double tolerance)
  {
    if (err <= tolerance)
      deallog << name << ": OK" << std::endl;
    else
      deallog << name << ": rel_err = " << err << " > " << tolerance << std::endl;
  }

} // namespace deformed_mesh_test

#endif
