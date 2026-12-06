-- Students must not read answer explanations or hints before submitting.
-- The app reads these columns only through the backend service role.
revoke select (explanation, hint) on public.question_bank from authenticated;
