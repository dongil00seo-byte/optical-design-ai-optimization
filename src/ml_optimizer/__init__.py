"""Phase 4: AI/ML-Enhanced Optical Optimization Engine (Cross-Platform float64).

Modules:
- `l2o_damping_net`: Track A — L2O Neural Damping & Low-Rank Preconditioner
- `starting_point_gen`: Track B — Conditional VAE Starting-Point Proposer + Manifold Projection
- `surrogate_mtf`: Track C — Differentiable FFT PSF/MTF Engine & Multiphysics Surrogate
- `hybrid_pipeline`: End-to-End Track A + B + C Hybrid Optical Optimization Pipeline
"""

from .l2o_damping_net import (
    L2ODLSConfig,
    L2ODLSOptimizer,
    L2ODampingNetwork,
    L2OFeatures,
    L2OPrediction,
    TrainingHistory,
    extract_l2o_features,
    solve_preconditioned_kkt_step,
)
from .starting_point_gen import (
    CandidateSummary,
    ConditionalLensGenerator,
    GenerativeProposalResult,
    TargetOpticalSpec,
    project_to_feasible_manifold,
    random_init_and_refine,
    scale_lens_to_efl,
)
from .surrogate_mtf import (
    DifferentiableFFTMTF,
    FFTMTFEvaluation,
    FieldMTFResult,
    MultiphysicsPrediction,
    MultiphysicsSurrogate,
    analytical_diffraction_mtf,
    generate_synthetic_multiphysics_dataset,
)
from .hybrid_pipeline import (
    HybridOptimizationReport,
    HybridOpticalPipeline,
    HybridPipelineConfig,
    constrained_mtf_multiphysics_polish,
)

__all__ = [
    "L2ODLSConfig",
    "L2ODLSOptimizer",
    "L2ODampingNetwork",
    "L2OFeatures",
    "L2OPrediction",
    "TrainingHistory",
    "extract_l2o_features",
    "solve_preconditioned_kkt_step",
    "CandidateSummary",
    "ConditionalLensGenerator",
    "GenerativeProposalResult",
    "TargetOpticalSpec",
    "project_to_feasible_manifold",
    "random_init_and_refine",
    "scale_lens_to_efl",
    "DifferentiableFFTMTF",
    "FFTMTFEvaluation",
    "FieldMTFResult",
    "MultiphysicsPrediction",
    "MultiphysicsSurrogate",
    "analytical_diffraction_mtf",
    "generate_synthetic_multiphysics_dataset",
    "HybridOptimizationReport",
    "HybridOpticalPipeline",
    "HybridPipelineConfig",
    "constrained_mtf_multiphysics_polish",
]
