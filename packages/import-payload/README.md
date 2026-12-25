# One-time source import payload

This directory temporarily carries the SHA-256-pinned source archive as numbered Base64 text chunks because the repository connector supports text file commits but not binary Git blobs.

- Reassembled archive: `packages/releases/omega-x-unified-import-2026-12-25.tar.xz`
- Expected SHA-256: `9688cf38b2d2b68148297911850c46fb2d263c75c4739f35662884e362b5dee7`
- Archive inventory: 49 files: the complete tested 0.2.0 pipeline (41 files), 94-page and 85-page PDF text extracts, source-code extracts, source provenance and previous release history.
- The import workflow verifies the digest, rejects unsafe tar paths and links, runs the complete test suite, then commits the extracted source tree and original archive.
- The numbered chunks are removed only by the post-test import commit.
- No model checkpoint is inside this archive.
