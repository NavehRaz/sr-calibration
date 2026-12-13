"""sraging's own profile estimator on the engine (spec 006b; layer L3, research R1).

The layer sits above the engine (`sraging.engine`) and below the calibrators: a calibrator imports it, never the reverse.
Spec 001's claims closure does not reach it: a closure file that imported it would be a closure edit, listed in
tests/acceptance/test_results_006b.py's CLOSURE_EDITS_006B with its task.

Modules, as they land:
- `objective`: CohortObjective, v0.3.3's exact likelihood contract on an Evaluator (two memos, the box, the counters),
  and the JointObjective over a ParameterMap (gradient A^T g);
- `coords`: Coordinate (a name, a transform, a box and a role: claimed, nuisance or fixed) and ParameterMap;
- `walker`: v0.3.3's top level over named coordinates, and the configurations;
- `stages`: jax2 1.0.1's stages as named switches (re-fit, inner polish, bisection, widening), and re-centring;
- `leverage`: the leverage check on profile_engine's own objective.
"""

from sraging.inference.coords import Coordinate, ParameterMap
from sraging.inference.objective import CohortObjective, JointObjective
from sraging.inference.walker import Configuration, fit, mle_stage, v033_configuration

__all__ = ["Coordinate", "ParameterMap", "CohortObjective", "JointObjective", "Configuration", "fit", "mle_stage",
           "v033_configuration"]
