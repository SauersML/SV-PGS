"""The modules that learn the prior, for a study or a test that puts something of its own in place of one of their functions."""
from __future__ import annotations

from sv_pgs import line_integrals, prior_curvature, prior_evidence, prior_search, scale_mixture, tilted_laws

ENGINE = (line_integrals, prior_curvature, prior_evidence, prior_search, scale_mixture, tilted_laws)
