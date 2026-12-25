import { useState } from "react";
import { supabase } from "../../lib/supabase";
import { Button } from "../ui/Button";
import { Input } from "../ui/Input";
import { ShieldCheck, AlertCircle } from "lucide-react";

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
 * Shown to a signed-in account that arrived without a date of birth, which is
 * what a Google sign-in produces. The account cannot go further until the age
 * is declared, and an under-18 has to have a guardian's consent recorded
 * before the rest of the app opens.
 */
export function AgeConsentGate({ onDone }: { onDone: () => void }) {
  const [dateOfBirth, setDateOfBirth] = useState("");
  const [guardianName, setGuardianName] = useState("");
  const [guardianEmail, setGuardianEmail] = useState("");
  const [guardianConsent, setGuardianConsent] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  const age = ageOnDate(dateOfBirth);
  const needsGuardian = age !== null && age >= 0 && age < 18;

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setError("");

    if (age === null) {
      setError("Enter your date of birth to continue.");
      return;
    }
    if (age < 0 || age > 120) {
      setError("That date of birth does not look right. Check it and try again.");
      return;
    }

    const data: Record<string, unknown> = { date_of_birth: dateOfBirth };
    if (age < 18) {
      if (!guardianConsent || !guardianName.trim() || !guardianEmail.trim()) {
        setError(
          "A parent or guardian has to give consent before this account can be used.",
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
      onDone();
    } catch {
      setError("We could not save that. Check your connection and try again.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="min-h-screen bg-cream px-5 py-10 text-dark sm:px-8">
      <div className="mx-auto w-full max-w-lg rounded-3xl border border-neutral-200 bg-white p-6 shadow-sm sm:p-8">
        <p className="text-sm font-semibold uppercase tracking-[0.16em] text-primary-600">
          One more thing
        </p>
        <h1 className="mt-3 text-2xl font-extrabold tracking-[-0.02em] sm:text-3xl">
          Tell us your date of birth
        </h1>
        <p className="mt-3 text-sm leading-relaxed text-neutral-600">
          We ask every account this once, so the right safeguards are in place
          for younger learners. It is stored with your account and never shown
          to anyone else.
        </p>

        <form onSubmit={handleSubmit} className="mt-6 space-y-5">
          <Input
            label="Date of Birth"
            type="date"
            autoComplete="bday"
            value={dateOfBirth}
            onChange={(e) => setDateOfBirth(e.target.value)}
            required
            max={new Date().toISOString().slice(0, 10)}
            className="!rounded-xl py-3"
          />

          {needsGuardian && (
            <div className="space-y-4 rounded-2xl border border-primary-200 bg-primary-50/60 p-4">
              <div className="flex items-start gap-2">
                <ShieldCheck
                  className="mt-0.5 h-5 w-5 shrink-0 text-primary-700"
                  aria-hidden="true"
                />
                <div>
                  <p className="text-sm font-semibold text-primary-900">
                    A parent or guardian needs to give consent
                  </p>
                  <p className="mt-1 text-sm leading-relaxed text-primary-900/80">
                    Because this account belongs to someone under 18, their
                    parent or guardian has to agree before it can be used. Add
                    their details and confirm below.
                  </p>
                </div>
              </div>
              <Input
                label="Guardian's name"
                type="text"
                autoComplete="name"
                value={guardianName}
                onChange={(e) => setGuardianName(e.target.value)}
                required
                placeholder="Parent or guardian's full name"
                className="!rounded-xl py-3"
              />
              <Input
                label="Guardian's email"
                type="email"
                autoComplete="email"
                value={guardianEmail}
                onChange={(e) => setGuardianEmail(e.target.value)}
                required
                placeholder="guardian@example.com"
                className="!rounded-xl py-3"
              />
              <label className="flex cursor-pointer items-start gap-3 text-sm leading-relaxed text-primary-900">
                <input
                  type="checkbox"
                  checked={guardianConsent}
                  onChange={(e) => setGuardianConsent(e.target.checked)}
                  className="mt-1 h-4 w-4 rounded border-primary-400 text-primary-700"
                />
                <span>
                  I am this learner's parent or legal guardian and I consent to
                  their Evater account, including the practice results kept on
                  it.
                </span>
              </label>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-4 text-sm leading-relaxed text-red-800"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <p>{error}</p>
            </div>
          )}

          <Button
            type="submit"
            className="w-full !rounded-xl !bg-primary-700 py-3 text-base font-semibold hover:!bg-primary-800"
            loading={saving}
          >
            Continue
          </Button>
        </form>
      </div>
    </div>
  );
}
