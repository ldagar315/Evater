# Pre-answer feedback privacy fix

Integration base: 5149556. Backend-only, separate from the Class 10 feature.

- The public question query no longer selects explanation or hint.
- The public serializer returns null for those fields, even if supplied a row
  containing them. Keys and answer specifications remain excluded.
- Post-submit scoring still returns the stored explanation. Three regression
  tests cover public shape, select columns and post-submit preservation.

24 targeted tests pass. Full suite before the added preservation test had
430 passes; its two failures and six setup errors exactly reproduce on the
unmodified base (428 passes). Errors are missing prerender output in this
backend-only checkout. Failures are existing CORS and stale static-paper tests.
No frontend change. No claim of live API verification or production security.

## Review and rollout checks

1. Review this backend change separately from grade selection/content staging.
2. After an approved backend deployment, use the real authenticated Class 8
   student flow: initial, next-block and saved-test question responses must not
   expose explanation, hint, answer specification or correct-option fields.
3. Submit a real authorised test attempt and confirm feedback still includes
   explanation. Check old test/resume flows as well as fresh practice.
4. Separately review the proposed database column-grant restriction. Direct
   authenticated database access reportedly still reads explanation/hint.
   Removing them from API output does not fix direct access.
5. Apply no grant change without source-grounded owner approval and verified
   client dependencies. The separate SQL defaults to ROLLBACK and is not run.
6. Verify denied direct reads and successful post-submit service-role feedback
   after any approved grant change. Roll back only with an explicit assessment
   of the resulting exposure, not as an automatic recovery step.

No DB writes, deploy, settings change or merges performed by this PR.
