# Local verification harness

GitHub Actions is not a release gate for this repository. The authoritative fallback is the local harness:

    python -m pip install -e ".[test]"
    python scripts/local_verify.py --output verification/local-verify.json

The harness runs:

1. compileall for src and tests;
2. branch-aware pytest through coverage;
3. coverage report;
4. repository SHA, branch, working-tree state, platform and step receipts.

The JSON output is refused when the target already exists, so an old report cannot be silently overwritten. A non-zero exit code means the verification is FAIL. A passing report proves the software checks executed in that checkout; it does not prove that original OMEGA-X weights exist or that the model is trained.

The harness does not require network access, GitHub Actions, a cloud runner, Docker or external model weights.
