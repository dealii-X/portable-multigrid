// Declaration of the timing run of program.cc. Its definition is in
// elasticity_residual.templates.h; one translation unit per (material, degree)
// instantiates it (instantiation.cc.in, instantiations.cmake), so that the
// kernels of the combinations compile in parallel.

#ifndef elasticity_residual_h
#define elasticity_residual_h

#include "operators/portable_elasticity_operator.h"

using Number = double;

using MaterialLinear = dealii::Portable::LinearElasticMaterial<3, Number>;
using MaterialSvk    = dealii::Portable::SaintVenantKirchhoffMaterial<3, Number>;
using MaterialOgden  = dealii::Portable::OgdenMaterial<3, Number>;

template <int degree, typename Material>
int
run(const double target_n_dofs, const int n_repetitions, const unsigned int cells_per_batch);

#endif
