import { useState } from 'react'
import { CheckCircle2, Loader2 } from 'lucide-react'
import { supabase } from '../lib/supabase'
import { useAuthContext } from '../contexts/AuthContext'

/**
 * Shown at the very end of a practice review, and only to anonymous visitors
 * who have already seen their score and every explanation. Turning the
 * anonymous session into a real account keeps the attempts already recorded,
 * because the auth user id never changes - only the email attached to it.
 */
export function KeepProgressCard() {
  const { user } = useAuthContext()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [status, setStatus] = useState<'idle' | 'saving' | 'saved'>('idle')
  const [error, setError] = useState<string | null>(null)

  if (!user?.is_anonymous) return null

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (status === 'saving') return
    setStatus('saving')
    setError(null)
    const { error: updateError } = await supabase.auth.updateUser({ email, password })
    if (updateError) {
      setStatus('idle')
      setError(updateError.message)
      return
    }
    setStatus('saved')
  }

  if (status === 'saved') {
    return (
      <section className="rounded-3xl border border-emerald-200 bg-emerald-50 p-6 sm:p-8" aria-live="polite">
        <div className="flex items-start gap-3">
          <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-700" aria-hidden="true" />
          <div>
            <h2 className="text-lg font-bold text-dark">Progress saved</h2>
            <p className="mt-2 text-sm leading-6 text-neutral-700">
              We sent a confirmation link to <span className="font-semibold">{email}</span>. Confirm it and this
              session's practice is on your account, ready from any device.
            </p>
          </div>
        </div>
      </section>
    )
  }

  return (
    <section className="rounded-3xl border border-neutral-100 bg-white p-6 shadow-sm sm:p-8">
      <h2 className="text-lg font-bold text-dark">Keep this progress</h2>
      <p className="mt-2 max-w-xl text-sm leading-6 text-neutral-600">
        You practised without an account, so this session lives only in this browser. Add an email and a password to
        keep it, and pick up from where you left off next time.
      </p>
      <form onSubmit={submit} className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-end">
        <label className="flex-1 text-sm font-semibold text-dark">
          Email
          <input
            type="email"
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            className="mt-1 w-full rounded-xl border border-neutral-200 px-4 py-3 text-base font-normal text-dark focus:border-primary-500 focus:outline-none focus:ring-2 focus:ring-primary-200"
          />
        </label>
        <label className="flex-1 text-sm font-semibold text-dark">
          Password
          <input
            type="password"
            required
            minLength={6}
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            className="mt-1 w-full rounded-xl border border-neutral-200 px-4 py-3 text-base font-normal text-dark focus:border-primary-500 focus:outline-none focus:ring-2 focus:ring-primary-200"
          />
        </label>
        <button
          type="submit"
          disabled={status === 'saving'}
          className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl bg-primary-600 px-5 py-3 font-semibold text-white shadow-sm transition-colors hover:bg-primary-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {status === 'saving' && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
          Save my progress
        </button>
      </form>
      {error && <p className="mt-3 text-sm text-red-700" role="alert">{error}</p>}
    </section>
  )
}
