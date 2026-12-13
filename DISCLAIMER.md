# Intended Use and Disclaimer

**CardioVision AI is research, surgical-rehearsal, and education software. It is not a medical device.**

- It has not been cleared or approved by the FDA or any other regulator.
- It must not be used to diagnose, treat, or make clinical decisions for any patient.
- Segmentations, hemodynamic estimates, growth projections, "danger zone" overlays, and risk outputs are
  **approximations for teaching and rehearsal**. They are not validated against patient outcomes.
- The hemodynamic engine uses simplified physics (lumped-parameter / Bernoulli / orifice models and an
  optional physics-informed neural network). It does not replace full CFD or catheterization data.
- The conduction-system caution zone is an anatomical heuristic, not a patient-specific map of the
  conduction tissue.
- No risk model ships with this repository. The risk module only produces numbers after you train it on
  your own properly governed, de-identified dataset, and those numbers remain educational estimates.

Do not upload identifiable patient data to any deployment that is not covered by appropriate institutional
approvals, data-use agreements, and HIPAA-compliant infrastructure.
