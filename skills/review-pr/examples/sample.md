# Code Review: Add user authentication middleware

**PR**: #42
**Branch**: `feat/auth-middleware` -> `main`
**Author**: @developer
**Reviewed by**: Claude Code

---

## Summary

Adds JWT-based authentication middleware to the Express API. The implementation is solid overall — the token validation logic is correct and the middleware integrates cleanly. However, there's a critical issue with the error response leaking internal details, and the refresh token flow has a race condition.

**Verdict**: REQUEST_CHANGES

---

## Blockers

- [ ] **[blocker]** `src/middleware/auth.ts:47` — The catch block returns the full error object in the response body (`res.status(401).json({ error: err })`). When JWT verification fails due to an expired token, this leaks the server's secret key length and algorithm in the error details. Replace with a generic message: `res.status(401).json({ error: "Invalid or expired token" })`.

- [ ] **[blocker]** `src/routes/auth.ts:89` — The refresh token rotation has a TOCTOU race: the old token is validated at line 89 but not invalidated until line 102. Two concurrent requests with the same refresh token can both succeed, generating two valid access tokens. Fix by using an atomic compare-and-delete operation on the token store, or add a mutex/transaction around the rotation.

## Major Issues

- [ ] **[major]** `src/middleware/auth.ts:12` — `JWT_SECRET` is read from `process.env.JWT_SECRET` with a fallback to `"development-secret"`. This hardcoded fallback will silently be used in production if the env var is missing. Throw an error on startup if `JWT_SECRET` is not set in non-development environments.

- [ ] **[major]** `src/routes/auth.ts` — No tests for the refresh token endpoint. This is a security-critical flow. At minimum, test: valid refresh, expired refresh, reused refresh (replay attack), and concurrent refresh.

## Minor Issues

- [ ] **[minor]** `src/middleware/auth.ts:28` — The `TokenPayload` interface allows `role` to be `any`. Should be `"admin" | "user" | "viewer"` to match the roles enum defined in `src/types/roles.ts:5`.

- [ ] **[minor]** `src/utils/token.ts:15` — `expiresIn: 60 * 15` (15 minutes) is a magic number. Extract to a named constant like `ACCESS_TOKEN_TTL_SECONDS = 900`.

## Nits

- **[nit]** `src/middleware/auth.ts:3` — Unused import: `NextFunction` is imported twice (lines 3 and 5). Remove the duplicate.

- **[nit]** `src/routes/auth.ts:22` — `authenticateUser` would be clearer as `verifyCredentials` since it doesn't create a session, just checks the password.

## Praise

- **[praise]** Clean separation of token generation (`src/utils/token.ts`) from the middleware. This makes unit testing straightforward and keeps the middleware focused on request/response handling.

- **[praise]** Good use of TypeScript generics in `verifyToken<T extends TokenPayload>()` — makes the function reusable for different token types without losing type safety.

---

## Validation Results

```
$ ./scripts/validate.sh src/middleware/auth.ts src/routes/auth.ts src/utils/token.ts

=== Lint ===
src/middleware/auth.ts:3 - warning: 'NextFunction' is already imported (no-duplicate-imports)
1 warning, 0 errors

=== Type Check ===
No type errors found.

=== Tests ===
PASS src/middleware/__tests__/auth.test.ts (12 tests)
SKIP src/routes/__tests__/auth.test.ts (file not found)
PASS src/utils/__tests__/token.test.ts (8 tests)

20 passed, 0 failed, 1 test file missing
```

## Files Reviewed

| File | Lines Changed | Notes |
|------|--------------|-------|
| `src/middleware/auth.ts` | +67 / -0 | New middleware, core of the PR |
| `src/routes/auth.ts` | +112 / -3 | Login + refresh endpoints |
| `src/utils/token.ts` | +34 / -0 | Token generation helpers |
| `src/types/auth.ts` | +15 / -0 | Type definitions |
| `package.json` | +2 / -0 | Added jsonwebtoken + @types |

---

## Checklist

- [x] Correctness: Logic is sound, edge cases handled
- [ ] Security: Token error leaks info, refresh race condition
- [x] Performance: No regressions
- [x] Design: Fits existing architecture
- [ ] Testing: Missing refresh token tests
- [x] Documentation: JSDoc on public functions
- [x] Compatibility: No breaking changes
