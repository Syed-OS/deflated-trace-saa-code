"""dtoed: deflated stochastic trace optimization for optimal experimental design.

Module map (details in ``code/ARCHITECTURE.md``):

* ``operators``  -- forward map, prior, sensors, PDE testbeds; explicit Ft and the
                    matrix-free ``PDEForward``
* ``linop``      -- the matrix-free operator protocol, solve counters, M_w = I + Ft^T W Ft
* ``krylov``     -- conjugate gradients and Lanczos quadrature with M_w
* ``dataspace``  -- exact criteria and shared-probe estimators from K = Ft Ft^T (Step 7.3)
* ``criteria``   -- admissible phi, U_phi, the A- and D-criteria (dense reference)
* ``deflation``  -- deflation subspaces Q (truncated SVD, pivoted QR; matrix-free randomized
                    SVD and sketch-then-pivot), column tails
* ``tailopt``    -- tail-optimal deflation (Fantope dual, weighted SVD, rounding, certificates)
* ``reduced``    -- exact reduction to the row space of Ft
* ``estimators`` -- compressed, deflated shared-probe SAA (A by CG, D via Lanczos), probe levels
* ``optimizers`` -- sequential QP, Frank--Wolfe, projected gradient on the design simplex
* ``certify``    -- certified excess bounds with fresh probes
* ``benchmarks`` -- synthetic dictionaries (controlled spectrum and tail profile) and designs
* ``repro``      -- seeds, run metadata, raw-output archiving (code protocol)
* ``plotting``   -- house figure style
"""
__version__ = "0.0.1"
