#ifndef newton_elasticity_mixed_precision_h
#define newton_elasticity_mixed_precision_h

// The pieces of a preconditioner in another number type than the outer
// solver: the copy of the locally owned entries of a device vector into a
// vector of another number type, and the material in another number type.

#include <deal.II/base/memory_space.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

// the materials; the operator header includes what the kernel header needs
#include "operators/portable_elasticity_operator.h"

DEAL_II_NAMESPACE_OPEN

// dst = src on the locally owned entries, rounded to the number type of dst
template <typename To, typename From>
void
convert_vector(LinearAlgebra::distributed::Vector<To, MemorySpace::Default>         &dst,
               const LinearAlgebra::distributed::Vector<From, MemorySpace::Default> &src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());
  using ExecutionSpace = MemorySpace::Default::kokkos_space::execution_space;
  To         *out      = dst.get_values();
  const From *in       = src.get_values();
  Kokkos::parallel_for(
    "convert_vector",
    Kokkos::RangePolicy<ExecutionSpace>(0, src.locally_owned_size()),
    KOKKOS_LAMBDA(const int i) { out[i] = static_cast<To>(in[i]); });
  Kokkos::fence();
}



// Material with the number type To in place of its own
template <typename Material, typename To>
struct RebindMaterial;

template <int dim, typename Number, typename To>
struct RebindMaterial<Portable::SaintVenantKirchhoffMaterial<dim, Number>, To>
{
  using type = Portable::SaintVenantKirchhoffMaterial<dim, To>;

  static type
  convert(const Portable::SaintVenantKirchhoffMaterial<dim, Number> &m)
  {
    return {static_cast<To>(m.lambda), static_cast<To>(m.mu)};
  }
};

template <int dim,
          typename Number,
          Portable::EigenSolver        eigen_solver,
          Portable::OgdenLinearization linearization,
          typename To>
struct RebindMaterial<Portable::OgdenMaterial<dim, Number, eigen_solver, linearization>, To>
{
  using type = Portable::OgdenMaterial<dim, To, eigen_solver, linearization>;

  static type
  convert(const Portable::OgdenMaterial<dim, Number, eigen_solver, linearization> &m)
  {
    return {static_cast<To>(m.mu1),
            static_cast<To>(m.alpha1),
            static_cast<To>(m.mu2),
            static_cast<To>(m.alpha2),
            static_cast<To>(m.kappa)};
  }
};

template <int dim, typename Number, typename Material, typename To>
struct RebindMaterial<Portable::AffineGradientMaterial<dim, Number, Material>, To>
{
  using Base = RebindMaterial<Material, To>;
  using type = Portable::AffineGradientMaterial<dim, To, typename Base::type>;

  static type
  convert(const Portable::AffineGradientMaterial<dim, Number, Material> &m)
  {
    return type(Base::convert(m), Tensor<2, dim, To>(m.H));
  }
};

template <int dim, typename Number, typename Material, typename To>
struct RebindMaterial<Portable::RecomputedLinearization<dim, Number, Material>, To>
{
  using Base = RebindMaterial<Material, To>;
  using type = Portable::RecomputedLinearization<dim, To, typename Base::type>;

  static type
  convert(const Portable::RecomputedLinearization<dim, Number, Material> &m)
  {
    return type(Base::convert(m));
  }
};

DEAL_II_NAMESPACE_CLOSE

#endif
