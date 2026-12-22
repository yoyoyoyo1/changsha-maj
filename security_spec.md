# Firestore Security Specification — 岳麓茶馆 · 3D 长沙麻将

## 1. Data Invariants

1. **Owner-Only Profile Isolation**: Every document in `/users/{userId}` MUST belong strictly to `request.auth.uid == userId` (verified email required for writes) or an authenticated verified admin. No non-owner may read or list another user's profile.
2. **Master Gate Relational Sync**: Every document in `/users/{userId}/matchHistory/{matchId}` MUST verify that parent `/users/{userId}` exists (`exists(...)`) and its `uid == request.auth.uid` (`get(...).data.uid == request.auth.uid`).
3. **Immutable Identity & Temporal Integrity**:
   - `uid`, `ownerId`, `matchId`, and `createdAt` are strictly immutable after creation.
   - `createdAt == request.time` on `create`; `updatedAt == request.time` on `create` and `update`.
4. **Strict Key & Type Enforcement (Anti-Update-Gap)**:
   - Every create checks `data.keys().hasAll(...) && data.keys().hasOnly(...)`.
   - Every update runs `isValidUserProfile(incoming())` BEFORE checking `incoming().diff(existing()).affectedKeys().hasOnly(...)` action allowlists.
   - All string fields enforce explicit `.size()` bounds; all IDs match `^[a-zA-Z0-9_\-]+$`.
   - `catConfig.paintStrokes` is strictly bounded to `.size() <= 40`, and element 0 is type-checked as a map when non-empty.
5. **Terminal Record Protection**: `matchHistory` records represent completed round outcomes and cannot be modified by regular users (`allow update: if isAdmin()`).
6. **Admin Protection**: `/admins/{userId}` is strictly non-writable by clients (`allow write: if false`). Bootstrapped admin check requires BOTH `request.auth.token.email == "1399772300@qq.com"` AND `request.auth.token.email_verified == true`.
7. **Default Deny**: `match /{document=**} { allow read, write: if false; }` is the very first rule block.

## 2. The "Dirty Dozen" Attack Payloads (All Must Be Rejected)

1. **Identity Spoofing on Create**: Authenticated user `uidA` tries to create `/users/uidB` with `{ uid: "uidB", ... }`.
2. **Cross-Owner Profile Read (PII/Privacy Leak)**: Authenticated user `uidA` tries `get` on `/users/uidB`.
3. **Blanket Collection Scraping**: Authenticated user `uidA` tries `list` on `/users` without owning matching documents.
4. **Shadow Field Injection on Create**: User `uidA` creates `/users/uidA` with an extra ghost field `{ ..., isAdmin: true, role: "superadmin" }`.
5. **Shadow Update / Privilege Escalation**: User `uidA` updates `/users/uidA` adding `{ isAdmin: true }` or mutating immutable `uid` / `createdAt`.
6. **Value Poisoning on Allowed Update Field**: User `uidA` updates `catConfig` with an invalid breed `"hacked_breed"` or `displayName` exceeding 40 chars.
7. **Array Exhaustion (Denial of Wallet)**: User `uidA` writes `catConfig.paintStrokes` with 41+ items or non-map element `[123]`.
8. **ID Poisoning**: User `uidA` writes `/users/uidA/matchHistory/../../admin$bad` or an ID > 64 chars.
9. **Client Timestamp Forgery**: User `uidA` writes `createdAt` or `updatedAt` with a backdated timestamp instead of `request.time`.
10. **Orphaned Subcollection Write**: User `uidA` creates `/users/uidA/matchHistory/m1` when parent `/users/uidA` does NOT exist.
11. **Terminal Match History Tampering**: User `uidA` attempts `update` on an existing `/users/uidA/matchHistory/m1` to change `won: true` and `scoreDelta: 9999`.
12. **Admin Email Spoofing (Unverified Email)**: Attacker with `email: "1399772300@qq.com"` and `email_verified: false` tries to read/write another user's `/users/uidB` or write `/admins/attacker`.
