# Code Review: {{PR_TITLE}}

**PR**: #{{PR_NUMBER}}
**Branch**: `{{BRANCH}}` -> `{{BASE}}`
**Author**: {{AUTHOR}}
**Reviewed by**: Claude Code

---

## Summary

{{1-3 sentence summary of what this PR does and your overall assessment.}}

**Verdict**: {{APPROVE | REQUEST_CHANGES | COMMENT}}

---

## Blockers

{{List blocker-level issues here, or "None" if clean.}}

- [ ] **[blocker]** `{{file_path}}:{{line}}` — {{description of the issue, why it matters, and suggested fix}}

## Major Issues

{{List major issues, or "None".}}

- [ ] **[major]** `{{file_path}}:{{line}}` — {{description}}

## Minor Issues

{{List minor issues, or "None".}}

- [ ] **[minor]** `{{file_path}}:{{line}}` — {{description}}

## Nits

{{List nits, or "None".}}

- **[nit]** `{{file_path}}:{{line}}` — {{description}}

## Praise

{{At least one thing done well.}}

- **[praise]** {{description}}

---

## Validation Results

```
{{Paste output from scripts/validate.sh here}}
```

## Files Reviewed

| File | Lines Changed | Notes |
|------|--------------|-------|
| {{file_path}} | +{{added}} / -{{removed}} | {{brief note}} |

---

## Checklist

- [ ] Correctness: Logic is sound, edge cases handled
- [ ] Security: No vulnerabilities introduced
- [ ] Performance: No regressions or unnecessary complexity
- [ ] Design: Fits existing architecture
- [ ] Testing: Adequate coverage for new code paths
- [ ] Documentation: Complex logic is explained
- [ ] Compatibility: No breaking changes to existing contracts
