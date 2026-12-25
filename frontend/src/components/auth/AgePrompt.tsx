import { useEffect, useState } from "react";
import { supabase } from "../../lib/supabase";
import { Button } from "../ui/Button";
import { Input } from "../ui/Input";

const CONSENT_VERSION = "2026-12-25";

function ageOnDate(isoDate: string): number | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(isoDate)) return null;
  const [year, month, day] = isoDate.split("-").map(Number);
  const dob = new Date(Date.UTC(year, month - 1, day));
  if (
    dob.getUTCFullYear() !== year ||
    dob.getUTCMonth() !== month - 1 ||
    dob.getUTCDate() !== day
  ) {
    return null;
  }
  const now = new Date();
  let age = now.getUTCFullYear() - year;
  const hadBirthday =
    now.getUTCMonth() + 1 > month ||
    (now.getUTCMonth() + 1 === month && now.getUTCDate() >= day);
  if (!hadBirthday) age -= 1;
  return age;
}

/**
 * A dismissible prompt for an account that was created before we asked for a
 * date of birth. It never blocks anything: the account keeps working whether
 * or not the learner answers.
 */
export function AgePrompt({ userId }: { userId: string }) {
  const storageKey = `evater.agePromptDismissed.${userId}`;
  const [visible, setVisible] = useState(false);
  const [dateOfBirth, setDateOfBirth] = useState("");
  const [guardianName, setGuardianName] = useState("");
  const [guardianEmail, setGuardianEmail] = useState("");
  const [guardianConsent, setGuardianConsent] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    try {
      setVisible(window.localStorage.getItem(storageKey) !== "1");
    } catch {
      setVisible(true);
    }
  }, [storageKey]);

  const age = ageOnDate(dateOfBirth);
  const needsGuardian = age !== null && age >= 0 && age < 18;

  const dismiss = () => {
    try {
      window.localStorage.setItem(storageKey, "1");
    } catch {
      // A blocked localStorage should not stop the learner using the app.
    }
    setVisible(false);
  };

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    setError("");

    if (age === null) {
      setError("Enter a date of birth, or choose Not now.");
      return;
    }
    if (age < 0 || age > 120) {
      setError("That date of birth does not look right.");
      return;
    }

    const data: Record<string, unknown> = { date_of_birth: dateOfBirth };
    if (age < 18) {
      if (!guardianConsent || !guardianName.trim() || !guardianEmail.trim()) {
        setError(
          "Under 18 needs a parent or guardian's consent before we can save it.",
        );
        return;
      }
      data.guardian_consent_at = new Date().toISOString();
      data.guardian_consent_name = guardianName.trim();
      data.guardian_consent_email = guardianEmail.trim();
      data.guardian_consent_version = CONSENT_VERSION;
    }

    setSaving(true);
    try {
      const { error: updateError } = await supabase.auth.updateUser({ data });
      if (updateError) {
        setError(updateError.message);
        return;
      }
      dismiss();
    } catch {
      setError("We could not save that. Try again in a moment.");
    } finally {
      setSaving(false);
    }
  };

  if (!visible) return null;

  return (
    <div className="fixed inset-x-3 bottom-3 z-50 mx-auto max-w-xl rounded-2xl border border-neutral-200 bg-white p-4 shadow-lg sm:inset-x-auto sm:right-6">
      <form onSubmit={handleSave} className="space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-sm font-extrabold text-dark">
              Add your date of birth
            </p>
            <p className="mt-1 text-xs leading-relaxed text-neutral-600">
              One field, once. It keeps the right safeguards around younger
              learners. You can skip it and keep using Evater.
            </p>
          </div>
          <button
            type="button"
            onClick={dismiss}
            className="rounded-lg px-2 py-1 text-xs font-semibold text-neutral-500 hover:text-dark"
          >
            Not now
          </button>
        </div>

        <Input
          label="Date of Birth"
          type="date"
          autoComplete="bday"
          value={dateOfBirth}
          onChange={(e) => setDateOfBirth(e.target.value)}
          max={new Date().toISOString().slice(0, 10)}
          className="!rounded-xl py-2"
        />

        {needsGuardian && (
          <div className="space-y-2 rounded-xl border border-primary-200 bg-primary-50/60 p-3">
            <p className="text-xs leading-relaxed text-primary-900">
              Under 18 needs a parent or guardian's consent. Add their details
              and tick the box, or choose Not now.
            </p>
            <Input
              label="Guardian's name"
              type="text"
              value={guardianName}
              onChange={(e) => setGuardianName(e.target.value)}
              className="!rounded-xl py-2"
            />
            <Input
              label="Guardian's email"
              type="email"
              value={guardianEmail}
              onChange={(e) => setGuardianEmail(e.target.value)}
              className="!rounded-xl py-2"
            />
            <label className="flex cursor-pointer items-start gap-2 text-xs leading-relaxed text-primary-900">
              <input
                type="checkbox"
                checked={guardianConsent}
                onChange={(e) => setGuardianConsent(e.target.checked)}
                className="mt-0.5 h-4 w-4 rounded border-primary-400 text-primary-700"
              />
              <span>
                I am this learner's parent or legal guardian and I consent to
                their Evater account.
              </span>
            </label>
          </div>
        )}

        {error && (
          <p role="alert" className="text-xs font-medium text-red-700">
            {error}
          </p>
        )}

        <Button
          type="submit"
          className="w-full !rounded-xl !bg-primary-700 py-2 text-sm font-semibold hover:!bg-primary-800"
          loading={saving}
        >
          Save date of birth
        </Button>
      </form>
    </div>
  );
}
