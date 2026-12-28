# L9-L12 ONTOS source-to-weight audit

Date: 2026-12-28

L9 VSA/NARS/Balke-Pearl: source defines static VSA binding, NARS revision and per-call causal LP arrays. Its vectors and knowledge graph are external. No persistent trainable embedding or projection tensors are defined. Table budget: 34,013,824.

L10 Heyting lattice: meet, join, implication and pseudo-negation are static scalar operators. No instance state or tensor parameters are defined. Table budget: 25,198,848.

L11 PolyTr monitor: stores only a Python halt-certainty scalar (default 0.80) and consumes external observation arrays. No trainable tensor is defined. Table budget: 14,952,448.

L12 computable M,R closure: stores two Python floats, energy budget (default 5.0 J) and enzyme health (initially 1.0), then updates scalar state. No learned tensor is defined. Table budget: 8,405,056.

All four source classes are runtime utilities, not checkpointable parameterized modules as listed. The auditor must keep temporary arrays and scalar runtime state separate from trained parameters.