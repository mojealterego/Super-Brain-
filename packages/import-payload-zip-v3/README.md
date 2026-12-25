# Verified OMEGA-X release payload v3

This is the fail-closed transfer and import gate for the OMEGA-X weights integration source archive 0.2.0.

Pinned release:
- Archive: 74,943 bytes
- SHA-256: `cd4465d5f476675b0b2da1ec810da0e9081ef72292ec922cff43ad5237e32afd`
- ZIP entries: 41 regular files
- Uncompressed size: 246,238 bytes
- Base64 length: 99,924 characters
- Parts expected: `part-001.b64` through `part-025.b64`
- Part sizes: 4,000 characters for 001–024; 3,924 for 025.

## Current gate

**Import is pending.** This documentation and importer change intentionally does not publish `READY`. The workflow cannot run until all 25 parts are transferred, checked, and committed with the exact marker.

The importer checks exact marker content, chunk inventory and lengths, strict Base64 decoding, archive size and SHA-256, ZIP entry count, uncompressed size, required files, duplicate names, traversal paths, encrypted entries, symlinks/non-regular entries, and compression methods. Existing targets are never overwritten. Extraction is staged and rolled back on publication errors.

The workflow tests the importer first, then authenticates and extracts the archive, installs CPU verification dependencies, runs the full release suite, performs compileall and the manifest CLI check, and only then commits the extracted source, original ZIP, and checksum.

This is source and integration tooling only. The original OX-Ultra checkpoint, trusted S_crit calibration data and PQC attestation material are not included. No model weights are claimed as integrated.
