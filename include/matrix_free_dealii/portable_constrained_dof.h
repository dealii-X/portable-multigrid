// Dirichlet constrained DoFs in the local_to_global map of the installed
// Portable::MatrixFree: numbers::invalid_unsigned_int before deal.II #20477,
// numbers::invalid_dof_index since (different with 64-bit indices).

#ifndef matrix_free_dealii_portable_constrained_dof_h
#define matrix_free_dealii_portable_constrained_dof_h

#include <deal.II/base/config.h>

#include <deal.II/base/types.h>

#include <Kokkos_Core.hpp>

namespace Copy
{
  namespace Portable
  {
    namespace internal
    {
      KOKKOS_INLINE_FUNCTION constexpr bool
      is_constrained_dof_index(const dealii::types::global_dof_index index)
      {
        return index == dealii::numbers::invalid_dof_index ||
               index == dealii::numbers::invalid_unsigned_int;
      }
    } // namespace internal
  } // namespace Portable
} // namespace Copy

#endif
