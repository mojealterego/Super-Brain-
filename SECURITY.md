# Security and model-weight integrity

- Treat checkpoint files, manifests, tokenizer files and index files as untrusted input.
- Never deserialize Python pickle checkpoints from untrusted sources.
- Safetensors inspection in this repository validates headers and byte ranges only; it does not prove semantic correctness or model provenance.
- SHA-256 binds bytes to a digest. It does not prove who produced those bytes.
- A candidate cannot be promoted without a trusted, independently verifiable attestation bound to the exact checkpoint digest and policy version.
- Never overwrite source weights. All transforms must write to a new candidate directory.
- Never substitute third-party weights for original OMEGA-X weights.
- Do not claim training, loading, certification or inference success without corresponding artifacts and execution evidence.
