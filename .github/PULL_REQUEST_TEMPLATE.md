## Summary
<!-- What does this PR change and why? Link the related issue if this is a new feature or architecture. -->

- Related issue: #

## Scope
- [ ] Bug fix
- [ ] Performance / kernel optimization
- [ ] New model architecture (isolated under `engine/<arch>/` and `<arch>/`)
- [ ] Server / tooling / docs

## Cost
<!-- What does this add to every future change? New paths through shared code, new env flags (and how each one goes away: promoted to default, or deleted), new files outside your module. "None" is a fine answer. -->

## Test environment
<!-- For docs or CPU-only changes, mark hardware checks N/A and say what you checked. -->
- **Hardware:** <!-- e.g., Mac Studio M5 Ultra 96 GB / MacBook Pro M4 Max 36 GB -->
- **macOS / Xcode CLT:** <!-- e.g., macOS 26.x -->
- **Tested commit SHA and baseline:** <!-- Include the agreed release tag for hardware outside the Studio gate. -->
- **Model / pack revision:** <!-- Include the exact variant used. -->
- **Coverage and known limitations:** <!-- Which paths ran? What remains unverified? -->

## Verification and measurements
<!-- Name the affected packs. For shared bugs, include the smallest regression test you can. -->
<!-- Paste exact commands run and key output (e.g., vtest/ntest/ctest/bench/spec, or reference logit/token comparison for a new model). -->

```text
```

## Checklist
- [ ] Tested the affected paths on Apple Silicon or explained why hardware checks do not apply
- [ ] Identified the active packs affected and checked for regressions
- [ ] No model weights, large binaries, or machine-specific paths/secrets committed
- [ ] AI tools were used (if checked, I have reviewed, understood, and run all submitted code)
- [ ] Documentation updated if flags, env vars, or architecture layout changed
