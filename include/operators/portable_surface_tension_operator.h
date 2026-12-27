#ifndef portable_surface_tension_operator_h
#define portable_surface_tension_operator_h

#include <deal.II/base/partitioner.h>
#include <deal.II/base/qprojector.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

#include "kernels/portable_surfactant.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // gamma independent of S: a dead load or the equilibration ramp
  template <typename Number>
  struct ConstantSurfaceTension
  {
    Number gamma;

    DEAL_II_HOST_DEVICE Number
    operator()(const unsigned int, const Number) const
    {
      return gamma;
    }

    DEAL_II_HOST_DEVICE Number
    derivative(const unsigned int, const Number) const
    {
      return Number(0.);
    }
  };

  // gamma(Gamma_{n+1}(S)) from the history of each face
  template <typename Number>
  struct WiechertSurfaceTension
  {
    WiechertSurfactant<Number>                                                        model;
    Kokkos::View<const SurfactantState<Number> *, MemorySpace::Default::kokkos_space> states;
    Number                                                                            dt;

    DEAL_II_HOST_DEVICE Number
    operator()(const unsigned int face, const Number area) const
    {
      return model.surface_tension(states(face), area, dt);
    }

    DEAL_II_HOST_DEVICE Number
    derivative(const unsigned int face, const Number area) const
    {
      return model.surface_tension_derivative(states(face), area, dt);
    }
  };



  namespace internal
  {
    // the data of the faces and the parts of the kernels: one face per thread
    // of a team, its work over the vector lanes, the cell DoFs of a vector in
    // thread scratch, Grad u at a face point, and the test integral
    // (Grad v, X_q) over dS0 added to dst. A cell DoF constrained to zero has
    // the index invalid_dof: read as 0, nothing added
    template <int dim, typename Number>
    struct SurfaceTensionKernelBase
    {
      using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;
      using TeamHandle     = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;
      using ScratchView =
        Kokkos::View<Number *, ExecutionSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
      using DeviceSpace = MemorySpace::Default::kokkos_space;

      Kokkos::View<const unsigned int **, DeviceSpace> dof_indices;      // [face][c n_base + b]
      Kokkos::View<const unsigned int *, DeviceSpace>  face_numbers;     // [face]
      Kokkos::View<const Number ***, DeviceSpace>      inverse_jacobian; // [face][q][d dim + e]
      Kokkos::View<const Number ***, DeviceSpace>      normal;           // [face][q][d]
      Kokkos::View<const Number **, DeviceSpace>       JxW;              // [face][q]
      Kokkos::View<const Number ****, DeviceSpace>     shape_gradients;  // [face_no][q][b][d]
      unsigned int                                     n_base;
      unsigned int                                     n_q;
      // H of u = H X + w (--periodic), added to Grad u of the linearization
      Tensor<2, dim, Number> macroscopic_gradient;

      static constexpr unsigned int invalid_dof = numbers::invalid_unsigned_int;

      // the face of a thread; past the last face if the league is not full
      KOKKOS_FUNCTION unsigned int
      face_index(const TeamHandle &team) const
      {
        return team.league_rank() * team.team_size() + team.team_rank();
      }

      KOKKOS_FUNCTION bool
      valid(const unsigned int face) const
      {
        return face < face_numbers.extent(0);
      }

      // makes the scratch writes of all lanes of a face visible to all
      // (Kokkos::single ends with __syncwarp of the lanes on CUDA)
      KOKKOS_FUNCTION static void
      lane_barrier(const TeamHandle &team)
      {
        Kokkos::single(Kokkos::PerThread(team), []() {});
      }

      KOKKOS_FUNCTION void
      load(const TeamHandle  &team,
           const unsigned int face,
           const Number      *src,
           const ScratchView &values) const
      {
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, dim * n_base),
                             [&](const unsigned int i)
                             {
                               const unsigned int index = dof_indices(face, i);
                               values(i) = (index == invalid_dof) ? Number(0.) : src[index];
                             });
      }

      // Grad u = (grad_xi u) J^-1 at face point q, values(c n_base + b) the
      // cell DoFs of the face's cell
      template <typename Values>
      KOKKOS_FUNCTION Tensor<2, dim, Number>
      gradient(const Values &values, const unsigned int face, const unsigned int q) const
      {
        const unsigned int face_no           = face_numbers(face);
        Number             grad_xi[dim][dim] = {};
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int b = 0; b < n_base; ++b)
            for (unsigned int d = 0; d < dim; ++d)
              grad_xi[c][d] += values(c * n_base + b) * shape_gradients(face_no, q, b, d);

        Tensor<2, dim, Number> result;
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int e = 0; e < dim; ++e)
            {
              Number value = 0.;
              for (unsigned int d = 0; d < dim; ++d)
                value += grad_xi[c][d] * inverse_jacobian(face, q, d * dim + e);
              result[c][e] = value;
            }
        return result;
      }

      // H + Grad u: the displacement gradient of the linearization
      template <typename Values>
      KOKKOS_FUNCTION Tensor<2, dim, Number>
                      displacement_gradient(const Values      &values,
                                            const unsigned int face,
                                            const unsigned int q) const
      {
        return macroscopic_gradient + gradient(values, face, q);
      }

      KOKKOS_FUNCTION Tensor<1, dim, Number>
                      reference_normal(const unsigned int face, const unsigned int q) const
      {
        Tensor<1, dim, Number> N;
        for (unsigned int c = 0; c < dim; ++c)
          N[c] = normal(face, q, c);
        return N;
      }

      // tensors(q dim^2 + c dim + d) = sum_e X_q[c][e] (J^-1)[d][e]
      KOKKOS_FUNCTION void
      store_test_tensor(const ScratchView            &tensors,
                        const unsigned int            face,
                        const unsigned int            q,
                        const Tensor<2, dim, Number> &X) const
      {
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int d = 0; d < dim; ++d)
            {
              Number value = 0.;
              for (unsigned int e = 0; e < dim; ++e)
                value += X[c][e] * inverse_jacobian(face, q, d * dim + e);
              tensors(q * dim * dim + c * dim + d) = value;
            }
      }

      // dst += sum_q (grad_xi v, tensors_q)
      KOKKOS_FUNCTION void
      integrate(const TeamHandle  &team,
                const unsigned int face,
                const ScratchView &tensors,
                Number            *dst) const
      {
        const unsigned int face_no = face_numbers(face);
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, dim * n_base),
                             [&](const unsigned int i)
                             {
                               const unsigned int c = i / n_base, b = i % n_base;
                               Number             value = 0.;
                               for (unsigned int q = 0; q < n_q; ++q)
                                 for (unsigned int d = 0; d < dim; ++d)
                                   value += tensors(q * dim * dim + c * dim + d) *
                                            shape_gradients(face_no, q, b, d);
                               const unsigned int index = dof_indices(face, i);
                               if (index != invalid_dof)
                                 Kokkos::atomic_add(&dst[index], value);
                             });
      }
    };



    // the residual: S = sum_q ||n*|| dS0 by a team reduction, then
    // (Grad v, gamma(S) d||n*||/dF) over dS0; stores S, gamma and dgamma/dS
    template <int dim, typename Number, typename Tension>
    struct SurfaceTensionResidualKernel : SurfaceTensionKernelBase<dim, Number>
    {
      using Base = SurfaceTensionKernelBase<dim, Number>;
      using typename Base::DeviceSpace;
      using typename Base::ExecutionSpace;
      using typename Base::ScratchView;
      using typename Base::TeamHandle;

      Kokkos::View<Number *, DeviceSpace>    areas;          // [face]
      Kokkos::View<Number *[2], DeviceSpace> tension_values; // [face]: gamma, dgamma/dS
      const Number                          *src;
      Number                                *dst;
      Tension                                tension;

      static std::size_t
      scratch_size(const unsigned int n_base, const unsigned int n_q)
      {
        // u, Grad u, then the test tensors (reusing Grad u)
        return ScratchView::shmem_size(dim * n_base) + ScratchView::shmem_size(n_q * dim * dim);
      }

      KOKKOS_FUNCTION void
      operator()(const TeamHandle &team) const
      {
        const unsigned int face = this->face_index(team);
        if (!this->valid(face))
          return;
        ScratchView u(team.thread_scratch(0), dim * this->n_base);
        ScratchView grad(team.thread_scratch(0), this->n_q * dim * dim);

        this->load(team, face, src, u);
        this->lane_barrier(team);

        Number area = 0.;
        Kokkos::parallel_reduce(
          Kokkos::ThreadVectorRange(team, this->n_q),
          [&](const unsigned int q, Number &sum)
          {
            const Tensor<2, dim, Number> grad_u = this->displacement_gradient(u, face, q);
            for (unsigned int c = 0; c < dim; ++c)
              for (unsigned int e = 0; e < dim; ++e)
                grad(q * dim * dim + c * dim + e) = grad_u[c][e];
            sum += area_ratio(grad_u, this->reference_normal(face, q)) * this->JxW(face, q);
          },
          area);

        const Number gamma = tension(face, area);
        Kokkos::single(Kokkos::PerThread(team),
                       [&]()
                       {
                         areas(face)             = area;
                         tension_values(face, 0) = gamma;
                         tension_values(face, 1) = tension.derivative(face, area);
                       });

        if (dst == nullptr)
          return;

        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, this->n_q),
                             [&](const unsigned int q)
                             {
                               Tensor<2, dim, Number> grad_u;
                               for (unsigned int c = 0; c < dim; ++c)
                                 for (unsigned int e = 0; e < dim; ++e)
                                   grad_u[c][e] = grad(q * dim * dim + c * dim + e);
                               const Tensor<2, dim, Number> P =
                                 area_ratio_derivative(grad_u, this->reference_normal(face, q));
                               this->store_test_tensor(grad,
                                                       face,
                                                       q,
                                                       (gamma * this->JxW(face, q)) * P);
                             });
        this->lane_barrier(team);
        this->integrate(team, face, grad, dst);
      }
    };



    // the tangent in the direction w at the linearization u:
    // (Grad v, gamma (d^2||n*||/dF^2) : Grad w + dgamma/dS dS[w] d||n*||/dF)
    // over dS0, dS[w] = sum_q (d||n*||/dF : Grad w) dS0 by a lane reduction
    template <int dim, typename Number>
    struct SurfaceTensionTangentKernel : SurfaceTensionKernelBase<dim, Number>
    {
      using Base = SurfaceTensionKernelBase<dim, Number>;
      using typename Base::DeviceSpace;
      using typename Base::ExecutionSpace;
      using typename Base::ScratchView;
      using typename Base::TeamHandle;

      Kokkos::View<const Number *[2], DeviceSpace> tension_values;
      const Number                                *linearization;
      const Number                                *src;
      Number                                      *dst;
      // gamma term: only its positive semi-definite part
      bool positive_part = false;

      static std::size_t
      scratch_size(const unsigned int n_base, const unsigned int n_q)
      {
        // u, w, the test tensors
        return 2 * ScratchView::shmem_size(dim * n_base) + ScratchView::shmem_size(n_q * dim * dim);
      }

      KOKKOS_FUNCTION void
      operator()(const TeamHandle &team) const
      {
        const unsigned int face = this->face_index(team);
        if (!this->valid(face))
          return;
        ScratchView u(team.thread_scratch(0), dim * this->n_base);
        ScratchView w(team.thread_scratch(0), dim * this->n_base);
        ScratchView tensors(team.thread_scratch(0), this->n_q * dim * dim);

        this->load(team, face, linearization, u);
        this->load(team, face, src, w);
        this->lane_barrier(team);

        const Number gamma   = tension_values(face, 0);
        const Number d_gamma = tension_values(face, 1);

        Number d_area = 0.;
        Kokkos::parallel_reduce(
          Kokkos::ThreadVectorRange(team, this->n_q),
          [&](const unsigned int q, Number &sum)
          {
            const Tensor<2, dim, Number> grad_u = this->displacement_gradient(u, face, q);
            const Tensor<2, dim, Number> H      = this->gradient(w, face, q);
            const Tensor<1, dim, Number> N      = this->reference_normal(face, q);
            const Number                 dS0    = this->JxW(face, q);
            Tensor<2, dim, Number> X;
            if (positive_part)
              {
                X = area_ratio_second_derivative_positive_part(grad_u, N, H);
              }
            else
              {
                X = area_ratio_second_derivative(grad_u, N, H);
              }
            this->store_test_tensor(tensors, face, q, (gamma * dS0) * X);
            const Tensor<2, dim, Number> P   = area_ratio_derivative(grad_u, N);
            Number                       P_H = 0.;
            for (unsigned int c = 0; c < dim; ++c)
              for (unsigned int e = 0; e < dim; ++e)
                P_H += P[c][e] * H[c][e];
            sum += P_H * dS0;
          },
          d_area);

        if (d_gamma != Number(0.))
          {
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, this->n_q),
                                 [&](const unsigned int q)
                                 {
                                   const Tensor<2, dim, Number> P =
                                     area_ratio_derivative(this->displacement_gradient(u, face, q),
                                                           this->reference_normal(face, q));
                                   const Number factor = d_gamma * d_area * this->JxW(face, q);
                                   for (unsigned int c = 0; c < dim; ++c)
                                     for (unsigned int d = 0; d < dim; ++d)
                                       {
                                         Number value = 0.;
                                         for (unsigned int e = 0; e < dim; ++e)
                                           value +=
                                             P[c][e] * this->inverse_jacobian(face, q, d * dim + e);
                                         tensors(q * dim * dim + c * dim + d) += factor * value;
                                       }
                                 });
          }
        this->lane_barrier(team);
        this->integrate(team, face, tensors, dst);
      }
    };


    // the diagonal of the tangent at the linearization u: for the cell DoF
    // i = (c, b) with G = e_c (x) Grad phi_b,
    // gamma (G, (d^2||n*||/dF^2) : G) over dS0 + dgamma/dS (dS[G])^2
    template <int dim, typename Number>
    struct SurfaceTensionDiagonalKernel : SurfaceTensionKernelBase<dim, Number>
    {
      using Base = SurfaceTensionKernelBase<dim, Number>;
      using typename Base::DeviceSpace;
      using typename Base::ExecutionSpace;
      using typename Base::ScratchView;
      using typename Base::TeamHandle;

      Kokkos::View<const Number *[2], DeviceSpace> tension_values;
      const Number                                *linearization;
      Number                                      *dst;

      static std::size_t
      scratch_size(const unsigned int n_base, const unsigned int n_q)
      {
        // u, Grad u
        return ScratchView::shmem_size(dim * n_base) + ScratchView::shmem_size(n_q * dim * dim);
      }

      KOKKOS_FUNCTION void
      operator()(const TeamHandle &team) const
      {
        const unsigned int face = this->face_index(team);
        if (!this->valid(face))
          return;
        ScratchView u(team.thread_scratch(0), dim * this->n_base);
        ScratchView grad(team.thread_scratch(0), this->n_q * dim * dim);

        this->load(team, face, linearization, u);
        this->lane_barrier(team);
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, this->n_q),
                             [&](const unsigned int q)
                             {
                               const Tensor<2, dim, Number> grad_u =
                                 this->displacement_gradient(u, face, q);
                               for (unsigned int c = 0; c < dim; ++c)
                                 for (unsigned int e = 0; e < dim; ++e)
                                   grad(q * dim * dim + c * dim + e) = grad_u[c][e];
                             });
        this->lane_barrier(team);

        const Number       gamma   = tension_values(face, 0);
        const Number       d_gamma = tension_values(face, 1);
        const unsigned int face_no = this->face_numbers(face);
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, dim * this->n_base),
                             [&](const unsigned int i)
                             {
                               const unsigned int index = this->dof_indices(face, i);
                               if (index == this->invalid_dof)
                                 return;
                               const unsigned int c = i / this->n_base, b = i % this->n_base;
                               Number             stiffness = 0., d_area = 0.;
                               for (unsigned int q = 0; q < this->n_q; ++q)
                                 {
                                   Tensor<2, dim, Number> grad_u, G;
                                   for (unsigned int k = 0; k < dim; ++k)
                                     for (unsigned int e = 0; e < dim; ++e)
                                       grad_u[k][e] = grad(q * dim * dim + k * dim + e);
                                   for (unsigned int e = 0; e < dim; ++e)
                                     {
                                       Number value = 0.;
                                       for (unsigned int d = 0; d < dim; ++d)
                                         value += this->shape_gradients(face_no, q, b, d) *
                                                  this->inverse_jacobian(face, q, d * dim + e);
                                       G[c][e] = value;
                                     }
                                   const Tensor<1, dim, Number> N = this->reference_normal(face, q);
                                   const Tensor<2, dim, Number> A =
                                     area_ratio_second_derivative(grad_u, N, G);
                                   const Tensor<2, dim, Number> P =
                                     area_ratio_derivative(grad_u, N);
                                   const Number dS0 = this->JxW(face, q);
                                   for (unsigned int e = 0; e < dim; ++e)
                                     {
                                       stiffness += A[c][e] * G[c][e] * dS0;
                                       d_area += P[c][e] * G[c][e] * dS0;
                                     }
                                 }
                               Kokkos::atomic_add(&dst[index],
                                                  gamma * stiffness + d_gamma * d_area * d_area);
                             });
      }
    };



    // the cell DoFs of a face read from the vector
    template <typename Number>
    struct GlobalValues
    {
      Kokkos::View<const unsigned int **, MemorySpace::Default::kokkos_space> dof_indices;
      const Number                                                           *src;
      unsigned int                                                            face;

      KOKKOS_FUNCTION Number
      operator()(const unsigned int i) const
      {
        const unsigned int index = dof_indices(face, i);
        return (index == numbers::invalid_unsigned_int) ? Number(0.) : src[index];
      }
    };



    // over the face points (face n_q + q) of the linearization u with gamma
    // of the last residual: sum gamma (d||n*||/dF)_ij dS0 (row-major), then
    // sum gamma ||n*|| dS0 and sum ||n*|| dS0
    template <int dim, typename Number>
    struct SurfaceTensionStressKernel : SurfaceTensionKernelBase<dim, Number>
    {
      using value_type = double[];
      using size_type  = typename Kokkos::View<double *>::size_type;

      Kokkos::View<const Number *[2], typename SurfaceTensionKernelBase<dim, Number>::DeviceSpace>
                    tension_values;
      const Number *linearization;
      unsigned int  value_count = dim * dim + 2;

      KOKKOS_FUNCTION void
      operator()(const unsigned int i, value_type sums) const
      {
        const unsigned int           face = i / this->n_q, q = i % this->n_q;
        const GlobalValues<Number>   u{this->dof_indices, linearization, face};
        const Tensor<2, dim, Number> grad_u = this->displacement_gradient(u, face, q);
        const Tensor<1, dim, Number> N      = this->reference_normal(face, q);
        const Tensor<2, dim, Number> P      = area_ratio_derivative(grad_u, N);
        const double                 dS0    = this->JxW(face, q);
        const double                 gamma  = tension_values(face, 0);
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int d = 0; d < dim; ++d)
            sums[c * dim + d] += gamma * P[c][d] * dS0;
        const double ratio = area_ratio(grad_u, N);
        sums[dim * dim] += gamma * ratio * dS0;
        sums[dim * dim + 1] += ratio * dS0;
      }

      KOKKOS_FUNCTION void
      init(value_type sums) const
      {
        for (unsigned int i = 0; i < value_count; ++i)
          sums[i] = 0.;
      }

      KOKKOS_FUNCTION void
      join(value_type dst, const value_type src) const
      {
        for (unsigned int i = 0; i < value_count; ++i)
          dst[i] += src[i];
      }
    };


    // dst += scale int N . v dS0: the sum over the face points per cell DoF
    template <int dim, typename Number>
    struct NormalLoadKernel : SurfaceTensionKernelBase<dim, Number>
    {
      using Base = SurfaceTensionKernelBase<dim, Number>;
      using typename Base::DeviceSpace;
      using typename Base::ExecutionSpace;
      using typename Base::TeamHandle;

      Kokkos::View<const Number ***, DeviceSpace> shape_values; // [face_no][q][b]
      Number                                     *dst;
      Number                                      scale;

      KOKKOS_FUNCTION void
      operator()(const TeamHandle &team) const
      {
        const unsigned int face = this->face_index(team);
        if (!this->valid(face))
          return;
        const unsigned int face_no = this->face_numbers(face);
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, dim * this->n_base),
                             [&](const unsigned int i)
                             {
                               const unsigned int c = i / this->n_base, b = i % this->n_base;
                               Number             value = 0.;
                               for (unsigned int q = 0; q < this->n_q; ++q)
                                 value += this->normal(face, q, c) * shape_values(face_no, q, b) *
                                          this->JxW(face, q);
                               const unsigned int index = this->dof_indices(face, i);
                               if (index != Base::invalid_dof)
                                 Kokkos::atomic_add(&dst[index], scale * value);
                             });
      }
    };
  } // namespace internal



  // Surface tension on the boundary faces with one boundary id of a FE_Q^dim
  // or FE_SimplexP^dim system (face points of QGauss or QGaussSimplex with
  // n_q_points_1d): the residual (grad v, gamma(S_f) d||n*||/dF) over the reference
  // faces, with the deformed area S_f = int_f ||n*|| dS0 of each face. The
  // geometry is that of `mapping` in the reference configuration.
  // `constraints` as Portable::MatrixFree applies them: a constrained DoF is
  // read from its master and adds to it, or is zero; only these two kinds
  // (periodicity, symmetry). --periodic: set_macroscopic_gradient(H) for
  // u = H X + w with the vector w.
  template <int dim, typename Number>
  class SurfaceTensionOperator
  {
  public:
    using VectorType  = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
    using DeviceSpace = MemorySpace::Default::kokkos_space;

    SurfaceTensionOperator(const Mapping<dim>              &mapping,
                           const DoFHandler<dim>           &dof_handler,
                           const types::boundary_id         boundary_id,
                           const unsigned int               n_q_points_1d,
                           const AffineConstraints<Number> *constraints = nullptr);

    // H of the residual, tangent and stress from the next add_residual() on
    void
    set_macroscopic_gradient(const Tensor<2, dim> &H)
    {
      macroscopic_gradient = H;
    }

    // the locally owned faces of the boundary id
    unsigned int
    n_faces() const
    {
      return face_numbers.extent(0);
    }

    // dst += residual of gamma(face, S_face); then areas() holds S_face, and u
    // is the linearization of vmult_add()
    template <typename Tension>
    void
    add_residual(VectorType &dst, const VectorType &u, const Tension &tension) const;

    // dst += the tangent of the last add_residual() applied to src, with
    // dgamma/dS of its tension
    void
    vmult_add(VectorType &dst, const VectorType &src, const bool positive_part = false) const;

    // dst += the diagonal of the operator of vmult_add()
    void
    add_diagonal(VectorType &dst) const;

    // the linearization of another's last add_residual() at u (that rounded
    // to Number), e.g. a float tangent for a preconditioner
    template <typename OtherNumber>
    void
    linearize_from(const SurfaceTensionOperator<dim, OtherNumber> &other, const VectorType &u) const
    {
      AssertDimension(other.n_faces(), n_faces());
      const auto source = other.linearization_tension_values();
      const auto target = tension_values;
      Kokkos::parallel_for(
        "SurfaceTensionOperator::linearize_from",
        Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_faces()),
        KOKKOS_LAMBDA(const int f) {
          target(f, 0) = source(f, 0);
          target(f, 1) = source(f, 1);
        });
      Kokkos::fence();
      macroscopic_gradient = other.get_macroscopic_gradient();
      u_local.copy_locally_owned_data_from(u);
      u_local.update_ghost_values();
      linearized = true;
    }

    // gamma and dgamma/dS of the last add_residual()
    Kokkos::View<const Number *[2], DeviceSpace>
    linearization_tension_values() const { return tension_values; }

    Tensor<2, dim> get_macroscopic_gradient() const
    {
      return macroscopic_gradient;
    }

    // dst += scale int N . v dS0 with the reference normal N: the dead load
    // t_0 = -p N of a pressure p is add_normal_load(dst, p) in the residual
    void
    add_normal_load(VectorType &dst, const Number scale) const;

    // at the last add_residual(), over all faces of all ranks: the surface
    // stress int gamma d||n*||/dF dS0 (row-major), int gamma da and the
    // current area int da (ExaDG's int_Gamma P_gamma dA of the macroscopic
    // stress and its mean surface tension)
    std::array<double, dim * dim + 2>
    integrate_stress() const;

    // S_face of the last add_residual() or compute_areas()
    const Kokkos::View<Number *, DeviceSpace> &
    areas() const
    {
      return face_areas;
    }

    // S_face only, e.g. for the history update after a converged step
    void
    compute_areas(const VectorType &u) const;

    // the history after a converged step with the areas() of its last
    // residual: pinned to {model.equilibrium_concentration(), S_face} while
    // equilibrating, else model.next_state()
    void
    update_states(const Kokkos::View<SurfactantState<Number> *, DeviceSpace> &states,
                  const WiechertSurfactant<Number>                           &model,
                  const Number                                                dt,
                  const bool                                                  equilibrating) const;

    // over all faces of all ranks
    struct Summary
    {
      double area;
      double concentration_min, concentration_max;
      double gamma_min, gamma_max;
    };

    // the area S, Gamma and gamma(Gamma) of the states
    Summary
    summary(const Kokkos::View<SurfactantState<Number> *, DeviceSpace> &states,
            const WiechertSurfactant<Number>                           &model) const;

    // the sum of areas()
    double
    total_area() const;

  private:
    template <typename Tension>
    void
    run(const VectorType &u, const Tension &tension, VectorType *dst) const;

    // one face per thread of a team, the work of a face over the smallest
    // power of two of vector lanes >= max(dim n_base, n_q), up to 32;
    // threads_per_team / lanes faces per team
    template <typename Kernel>
    Kokkos::TeamPolicy<typename Kernel::ExecutionSpace>
    face_policy(const Kernel &kernel, const std::size_t scratch_per_face) const
    {
      using Policy                   = Kokkos::TeamPolicy<typename Kernel::ExecutionSpace>;
      constexpr int threads_per_team = 128;
      const int     n_lanes          = std::max<int>(dim * n_base, n_q);
      int           lanes            = 1;
      while (lanes < n_lanes && lanes < 32)
        lanes *= 2;
      lanes = std::min(lanes, Policy::vector_length_max());

      Policy probe(1, Kokkos::AUTO, lanes);
      probe.set_scratch_size(0, Kokkos::PerThread(scratch_per_face));
      const int faces_per_team =
        std::max(1,
                 std::min(threads_per_team / lanes,
                          probe.team_size_max(kernel, Kokkos::ParallelForTag())));

      Policy policy((n_faces() + faces_per_team - 1) / faces_per_team, faces_per_team, lanes);
      policy.set_scratch_size(0, Kokkos::PerThread(scratch_per_face));
      return policy;
    }

    void
    set_base(internal::SurfaceTensionKernelBase<dim, Number> &kernel) const
    {
      kernel.dof_indices      = dof_indices;
      kernel.face_numbers     = face_numbers;
      kernel.inverse_jacobian = inverse_jacobian;
      kernel.normal           = normal;
      kernel.JxW              = JxW;
      kernel.shape_gradients  = shape_gradients;
      kernel.n_base           = n_base;
      kernel.n_q              = n_q;
      kernel.macroscopic_gradient = macroscopic_gradient;
    }

    unsigned int n_base;
    unsigned int n_q;

    mutable Tensor<2, dim, Number> macroscopic_gradient;

    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;

    Kokkos::View<unsigned int **, DeviceSpace> dof_indices;
    Kokkos::View<unsigned int *, DeviceSpace>  face_numbers;
    Kokkos::View<Number ***, DeviceSpace>      inverse_jacobian;
    Kokkos::View<Number ***, DeviceSpace>      normal;
    Kokkos::View<Number **, DeviceSpace>       JxW;
    Kokkos::View<Number ****, DeviceSpace>     shape_gradients;
    Kokkos::View<Number ***, DeviceSpace>      shape_values;

    mutable Kokkos::View<Number *, DeviceSpace>    face_areas;
    mutable Kokkos::View<Number *[2], DeviceSpace> tension_values;
    mutable bool                                   linearized = false;
    // u_local keeps the linearization (with ghosts) between add_residual()
    // and vmult_add()
    mutable VectorType u_local, r_local, src_local;
  };



  template <int dim, typename Number>
  SurfaceTensionOperator<dim, Number>::SurfaceTensionOperator(
    const Mapping<dim>              &mapping,
    const DoFHandler<dim>           &dof_handler,
    const types::boundary_id         boundary_id,
    const unsigned int               n_q_points_1d,
    const AffineConstraints<Number> *constraints)
  {
    const FiniteElement<dim> &fe = dof_handler.get_fe();
    AssertThrow(fe.n_components() == dim && fe.n_base_elements() == 1 &&
                  fe.element_multiplicity(0) == dim,
                ExcMessage("SurfaceTensionOperator: a system of dim scalar elements expected"));
    const FiniteElement<dim> &base = fe.base_element(0);

    n_base = base.n_dofs_per_cell();
    // hypercubes: QGauss, simplices: QGaussSimplex
    const auto reference_cell = fe.reference_cell();
    AssertThrow(reference_cell.is_hyper_cube() || reference_cell.is_simplex(), ExcNotImplemented());
    const Quadrature<dim - 1> face_quadrature =
      reference_cell.is_hyper_cube() ? Quadrature<dim - 1>(QGauss<dim - 1>(n_q_points_1d)) :
                                       Quadrature<dim - 1>(QGaussSimplex<dim - 1>(n_q_points_1d));
    n_q = face_quadrature.size();

    // the face points of each face number on the unit cell, default
    // orientation (only the cell of a boundary face reads them)
    const unsigned int           n_faces_per_cell = reference_cell.n_faces();
    std::vector<Quadrature<dim>> face_points;
    for (unsigned int f = 0; f < n_faces_per_cell; ++f)
      face_points.push_back(QProjector<dim>::project_to_face(
        reference_cell, face_quadrature, f, numbers::default_geometric_orientation));

    shape_gradients = Kokkos::View<Number ****, DeviceSpace>(
      "surface tension shape gradients", n_faces_per_cell, n_q, n_base, dim);
    auto shape_host = Kokkos::create_mirror_view(shape_gradients);
    for (unsigned int f = 0; f < n_faces_per_cell; ++f)
      for (unsigned int q = 0; q < n_q; ++q)
        for (unsigned int b = 0; b < n_base; ++b)
          {
            const Tensor<1, dim> g = base.shape_grad(b, face_points[f].point(q));
            for (unsigned int d = 0; d < dim; ++d)
              shape_host(f, q, b, d) = g[d];
          }
    Kokkos::deep_copy(shape_gradients, shape_host);

    shape_values     = Kokkos::View<Number ***, DeviceSpace>("surface tension shape values",
                                                         n_faces_per_cell,
                                                         n_q,
                                                         n_base);
    auto values_host = Kokkos::create_mirror_view(shape_values);
    for (unsigned int f = 0; f < n_faces_per_cell; ++f)
      for (unsigned int q = 0; q < n_q; ++q)
        for (unsigned int b = 0; b < n_base; ++b)
          values_host(f, q, b) = base.shape_value(b, face_points[f].point(q));
    Kokkos::deep_copy(shape_values, values_host);

    // the faces: cell DoFs as [component][base index], geometry from the
    // Jacobian J at the face points: N = J^-T N_ref / |J^-T N_ref|,
    // dS0 = det(J) |J^-T N_ref| w_q
    std::vector<std::unique_ptr<FEValues<dim>>> fe_values;
    for (unsigned int f = 0; f < n_faces_per_cell; ++f)
      fe_values.push_back(std::make_unique<FEValues<dim>>(
        mapping, fe, face_points[f], update_jacobians | update_inverse_jacobians));

    std::vector<std::pair<typename DoFHandler<dim>::active_cell_iterator, unsigned int>> faces;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const unsigned int f : cell->face_indices())
          if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == boundary_id)
            faces.emplace_back(cell, f);

    // a cell DoF as the operator uses it: itself, its master, or zero
    // (invalid_dof)
    const auto resolve = [&](const types::global_dof_index i) -> types::global_dof_index
    {
      if (constraints == nullptr || !constraints->is_constrained(i))
        return i;
      const auto *entries = constraints->get_constraint_entries(i);
      AssertThrow(constraints->get_inhomogeneity(i) == Number(0.) &&
                    (entries == nullptr || entries->empty() ||
                     (entries->size() == 1 && (*entries)[0].second == Number(1.))),
                  ExcMessage("SurfaceTensionOperator: only u_i = u_j and u_i = 0 constraints"));
      return (entries == nullptr || entries->empty()) ? numbers::invalid_dof_index :
                                                        (*entries)[0].first;
    };

    // the ghosts: the locally active DoFs and the masters of the faces
    const IndexSet owned  = dof_handler.locally_owned_dofs();
    IndexSet       ghosts = DoFTools::extract_locally_active_dofs(dof_handler);
    std::vector<types::global_dof_index> cell_dofs(fe.n_dofs_per_cell());
    if (constraints != nullptr)
      {
        std::vector<types::global_dof_index> masters;
        for (const auto &[cell, f] : faces)
          {
            cell->get_dof_indices(cell_dofs);
            for (const types::global_dof_index i : cell_dofs)
              if (const auto j = resolve(i); j != numbers::invalid_dof_index)
                masters.push_back(j);
          }
        std::sort(masters.begin(), masters.end());
        masters.erase(std::unique(masters.begin(), masters.end()), masters.end());
        ghosts.add_indices(masters.begin(), masters.end());
      }
    partitioner = std::make_shared<Utilities::MPI::Partitioner>(owned,
                                                                ghosts,
                                                                dof_handler.get_mpi_communicator());
    u_local.reinit(partitioner);
    r_local.reinit(partitioner);
    src_local.reinit(partitioner);

    const unsigned int n = faces.size();
    dof_indices =
      Kokkos::View<unsigned int **, DeviceSpace>("surface tension dofs", n, dim * n_base);
    face_numbers = Kokkos::View<unsigned int *, DeviceSpace>("surface tension faces", n);
    inverse_jacobian =
      Kokkos::View<Number ***, DeviceSpace>("surface tension J^-1", n, n_q, dim * dim);
    normal     = Kokkos::View<Number ***, DeviceSpace>("surface tension N", n, n_q, dim);
    JxW        = Kokkos::View<Number **, DeviceSpace>("surface tension dS0", n, n_q);
    face_areas = Kokkos::View<Number *, DeviceSpace>("surface tension areas", n);
    tension_values =
      Kokkos::View<Number *[2], DeviceSpace>("surface tension gamma and dgamma/dS", n);

    auto dofs_host    = Kokkos::create_mirror_view(dof_indices);
    auto faces_host   = Kokkos::create_mirror_view(face_numbers);
    auto inverse_host = Kokkos::create_mirror_view(inverse_jacobian);
    auto normal_host  = Kokkos::create_mirror_view(normal);
    auto JxW_host     = Kokkos::create_mirror_view(JxW);

    for (unsigned int i = 0; i < n; ++i)
      {
        const auto &[cell, f] = faces[i];
        faces_host(i)         = f;

        cell->get_dof_indices(cell_dofs);
        for (unsigned int j = 0; j < cell_dofs.size(); ++j)
          {
            const auto [c, b]            = fe.system_to_component_index(j);
            const types::global_dof_index index = resolve(cell_dofs[j]);
            dofs_host(i, c * n_base + b) =
              (index == numbers::invalid_dof_index) ?
                internal::SurfaceTensionKernelBase<dim, Number>::invalid_dof :
                partitioner->global_to_local(index);
          }

        const Tensor<1, dim> N_ref = reference_cell.face_normal_vector(f);

        fe_values[f]->reinit(cell);
        for (unsigned int q = 0; q < n_q; ++q)
          {
            const Tensor<2, dim> J     = Tensor<2, dim>(fe_values[f]->jacobian(q));
            const Tensor<2, dim> J_inv = Tensor<2, dim>(fe_values[f]->inverse_jacobian(q));
            const Tensor<1, dim> n     = transpose(J_inv) * N_ref;
            for (unsigned int d = 0; d < dim; ++d)
              {
                normal_host(i, q, d) = n[d] / n.norm();
                for (unsigned int e = 0; e < dim; ++e)
                  inverse_host(i, q, d * dim + e) = J_inv[d][e];
              }
            JxW_host(i, q) = determinant(J) * n.norm() * face_points[f].weight(q);
          }
      }
    Kokkos::deep_copy(dof_indices, dofs_host);
    Kokkos::deep_copy(face_numbers, faces_host);
    Kokkos::deep_copy(inverse_jacobian, inverse_host);
    Kokkos::deep_copy(normal, normal_host);
    Kokkos::deep_copy(JxW, JxW_host);
  }



  template <int dim, typename Number>
  template <typename Tension>
  void
  SurfaceTensionOperator<dim, Number>::run(const VectorType &u,
                                           const Tension    &tension,
                                           VectorType       *dst) const
  {
    u_local.copy_locally_owned_data_from(u);
    u_local.update_ghost_values();
    r_local = 0.;

    if (n_faces() > 0)
      {
        using Kernel = internal::SurfaceTensionResidualKernel<dim, Number, Tension>;
        Kernel kernel;
        set_base(kernel);
        kernel.areas          = face_areas;
        kernel.tension_values = tension_values;
        kernel.src            = u_local.get_values();
        kernel.dst            = (dst != nullptr) ? r_local.get_values() : nullptr;
        kernel.tension        = tension;

        Kokkos::parallel_for("SurfaceTensionOperator::residual",
                             face_policy(kernel, Kernel::scratch_size(n_base, n_q)),
                             kernel);
        Kokkos::fence();
      }
    linearized = (dst != nullptr);

    if (dst != nullptr)
      {
        r_local.compress(VectorOperation::add);
        dst->add(1., r_local);
      }
  }



  template <int dim, typename Number>
  template <typename Tension>
  void
  SurfaceTensionOperator<dim, Number>::add_residual(VectorType       &dst,
                                                    const VectorType &u,
                                                    const Tension    &tension) const
  {
    run(u, tension, &dst);
  }



  template <int dim, typename Number>
  void
  SurfaceTensionOperator<dim, Number>::vmult_add(VectorType       &dst,
                                                 const VectorType &src,
                                                 const bool        positive_part) const
  {
    Assert(linearized, ExcMessage("SurfaceTensionOperator::vmult_add() needs add_residual()"));
    src_local.copy_locally_owned_data_from(src);
    src_local.update_ghost_values();
    r_local = 0.;

    if (n_faces() > 0)
      {
        using Kernel = internal::SurfaceTensionTangentKernel<dim, Number>;
        Kernel kernel;
        set_base(kernel);
        kernel.tension_values = tension_values;
        kernel.linearization  = u_local.get_values();
        kernel.src            = src_local.get_values();
        kernel.dst            = r_local.get_values();
        kernel.positive_part  = positive_part;

        Kokkos::parallel_for("SurfaceTensionOperator::vmult",
                             face_policy(kernel, Kernel::scratch_size(n_base, n_q)),
                             kernel);
        Kokkos::fence();
      }

    src_local.zero_out_ghost_values();
    r_local.compress(VectorOperation::add);
    dst.add(1., r_local);
  }



  template <int dim, typename Number>
  void
  SurfaceTensionOperator<dim, Number>::add_diagonal(VectorType &dst) const
  {
    Assert(linearized, ExcMessage("SurfaceTensionOperator::add_diagonal() needs add_residual()"));
    r_local = 0.;

    if (n_faces() > 0)
      {
        using Kernel = internal::SurfaceTensionDiagonalKernel<dim, Number>;
        Kernel kernel;
        set_base(kernel);
        kernel.tension_values = tension_values;
        kernel.linearization  = u_local.get_values();
        kernel.dst            = r_local.get_values();

        Kokkos::parallel_for("SurfaceTensionOperator::add_diagonal",
                             face_policy(kernel, Kernel::scratch_size(n_base, n_q)),
                             kernel);
        Kokkos::fence();
      }

    r_local.compress(VectorOperation::add);
    dst.add(1., r_local);
  }



  template <int dim, typename Number>
  void
  SurfaceTensionOperator<dim, Number>::add_normal_load(VectorType &dst, const Number scale) const
  {
    r_local = 0.;
    if (n_faces() > 0)
      {
        using Kernel = internal::NormalLoadKernel<dim, Number>;
        Kernel kernel;
        set_base(kernel);
        kernel.shape_values = shape_values;
        kernel.dst          = r_local.get_values();
        kernel.scale        = scale;
        Kokkos::parallel_for("SurfaceTensionOperator::add_normal_load",
                             face_policy(kernel, 0),
                             kernel);
        Kokkos::fence();
      }
    r_local.compress(VectorOperation::add);
    dst.add(1., r_local);
  }



  template <int dim, typename Number>
  std::array<double, dim * dim + 2>
  SurfaceTensionOperator<dim, Number>::integrate_stress() const
  {
    Assert(linearized,
           ExcMessage("SurfaceTensionOperator::integrate_stress() needs add_residual()"));
    std::array<double, dim * dim + 2> sums{};
    if (n_faces() > 0)
      {
        internal::SurfaceTensionStressKernel<dim, Number> kernel;
        set_base(kernel);
        kernel.tension_values = tension_values;
        kernel.linearization  = u_local.get_values();
        Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> result(sums.data(),
                                                                                  sums.size());
        Kokkos::parallel_reduce("SurfaceTensionOperator::integrate_stress",
                                Kokkos::RangePolicy<DeviceSpace::execution_space>(0,
                                                                                  n_faces() * n_q),
                                kernel,
                                result);
      }
    Utilities::MPI::sum(ArrayView<const double>(sums.data(), sums.size()),
                        partitioner->get_mpi_communicator(),
                        ArrayView<double>(sums.data(), sums.size()));
    return sums;
  }



  template <int dim, typename Number>
  void
  SurfaceTensionOperator<dim, Number>::compute_areas(const VectorType &u) const
  {
    run(u, ConstantSurfaceTension<Number>{Number(0.)}, nullptr);
  }


  template <int dim, typename Number>
  void
  SurfaceTensionOperator<dim, Number>::update_states(
    const Kokkos::View<SurfactantState<Number> *, DeviceSpace> &states,
    const WiechertSurfactant<Number>                           &model,
    const Number                                                dt,
    const bool                                                  equilibrating) const
  {
    AssertDimension(states.extent(0), n_faces());
    const auto areas = face_areas;
    Kokkos::parallel_for(
      "SurfaceTensionOperator::update_states",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_faces()),
      KOKKOS_LAMBDA(const int f) {
        states(f) = equilibrating ?
                      SurfactantState<Number>{model.equilibrium_concentration(), areas(f)} :
                      model.next_state(states(f), areas(f), dt);
      });
    Kokkos::fence();
  }



  template <int dim, typename Number>
  double
  SurfaceTensionOperator<dim, Number>::total_area() const
  {
    const auto areas = face_areas;
    double     area  = 0.;
    Kokkos::parallel_reduce(
      "SurfaceTensionOperator::total_area",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n_faces()),
      KOKKOS_LAMBDA(const int f, double &sum) { sum += areas(f); },
      area);
    return Utilities::MPI::sum(area, partitioner->get_mpi_communicator());
  }



  template <int dim, typename Number>
  typename SurfaceTensionOperator<dim, Number>::Summary
  SurfaceTensionOperator<dim, Number>::summary(
    const Kokkos::View<SurfactantState<Number> *, DeviceSpace> &states,
    const WiechertSurfactant<Number>                           &model) const
  {
    AssertDimension(states.extent(0), n_faces());
    using Policy = Kokkos::RangePolicy<DeviceSpace::execution_space>;
    double area = 0., c_min = 0., c_max = 0., g_min = 0., g_max = 0.;
    Kokkos::parallel_reduce(
      "SurfaceTensionOperator::summary area",
      Policy(0, n_faces()),
      KOKKOS_LAMBDA(const int f, double &sum) { sum += states(f).area; },
      area);
    Kokkos::parallel_reduce(
      "SurfaceTensionOperator::summary Gamma min",
      Policy(0, n_faces()),
      KOKKOS_LAMBDA(const int f, double &m) {
        m = Kokkos::min(m, double(states(f).concentration));
      },
      Kokkos::Min<double>(c_min));
    Kokkos::parallel_reduce(
      "SurfaceTensionOperator::summary Gamma max",
      Policy(0, n_faces()),
      KOKKOS_LAMBDA(const int f, double &m) {
        m = Kokkos::max(m, double(states(f).concentration));
      },
      Kokkos::Max<double>(c_max));
    Kokkos::parallel_reduce(
      "SurfaceTensionOperator::summary gamma min",
      Policy(0, n_faces()),
      KOKKOS_LAMBDA(const int f, double &m) {
        m = Kokkos::min(m, double(model.surface_tension(states(f).concentration)));
      },
      Kokkos::Min<double>(g_min));
    Kokkos::parallel_reduce(
      "SurfaceTensionOperator::summary gamma max",
      Policy(0, n_faces()),
      KOKKOS_LAMBDA(const int f, double &m) {
        m = Kokkos::max(m, double(model.surface_tension(states(f).concentration)));
      },
      Kokkos::Max<double>(g_max));

    const MPI_Comm comm = partitioner->get_mpi_communicator();
    return {Utilities::MPI::sum(area, comm),
            Utilities::MPI::min(c_min, comm),
            Utilities::MPI::max(c_max, comm),
            Utilities::MPI::min(g_min, comm),
            Utilities::MPI::max(g_max, comm)};
  }
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
