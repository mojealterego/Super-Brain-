# Verified OMEGA-X source import payload v2

The 49-file tar.xz package is re-encoded from the exact locally verified archive `superbrain_omega_x_import_2026-12-25.tar.xz`.

- SHA-256: `9688cf38b2d2b68148297911850c46fb2d263c75c4739f35662884e362b5dee7`
- Archive size: 109,892 bytes
- Base64 payload size: 146,524 characters
- Parts: 33 ordered chunks: the first four chunks contain 8,000 characters each, the next 28 contain 4,000 characters each, and the final chunk contains 2,524 characters.
- Every chunk is stored as UTF-8 Base64 text in `part-001.b64` through `part-019.b64`.
- Import starts only after `READY` is committed. The workflow concatenates the parts, decodes Base64 with strict validation, checks SHA-256, rejects archive path traversal and links, confirms the exact inventory, runs all package tests and then commits extracted source, references, history and the original archive.
- Earlier unverified staging artifacts in `packages/import-payload/` are retained as historical artifacts and are not read by this workflow.
- No OX-Ultra checkpoint tensors are present in this archive.
