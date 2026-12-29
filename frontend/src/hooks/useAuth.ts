import { signOutSession, validateSessionUser } from '../lib/sessionRecovery'
import { authReturn } from '../lib/practiceTarget'
import { useEffect, useState } from 'react'
import { AuthChangeEvent, AuthError, Session, User } from '@supabase/supabase-js'
import { supabase } from '../lib/supabase'
import { supabaseConfigured } from '../lib/supabaseConfig'
import { BYPASS_AUTH, DEV_USER, logAuthBypassWarning } from '../lib/auth/devBypass'
import { attributionFields } from '../lib/attribution'

// A Google sign-in creates the account on the provider round trip, so the app
// only gets a chance to write the campaign parameters after the redirect comes
// back. Only an account created moments ago is written: an existing account
// that clicks a tagged link must not be relabelled to that campaign.
const OAUTH_ATTRIBUTION_WINDOW_MS = 10 * 60 * 1000
const oauthAttributionAttempted = new Set<string>()

async function attachOAuthAttribution(user: User | null): Promise<void> {
  try {
    if (!user) return
    if ((user as { is_anonymous?: boolean }).is_anonymous === true) return
    const provider = user.app_metadata?.provider
    if (!provider || provider === 'email') return
    const meta = (user.user_metadata ?? {}) as Record<string, unknown>
    if (meta.utm_campaign || meta.utm_source || meta.utm_medium || meta.utm_content || meta.utm_term) return
    if (oauthAttributionAttempted.has(user.id)) return
    const createdAt = Date.parse(user.created_at ?? '')
    if (!Number.isFinite(createdAt) || Date.now() - createdAt > OAUTH_ATTRIBUTION_WINDOW_MS) return
    const fields = attributionFields()
    if (Object.keys(fields).length === 0) return
    oauthAttributionAttempted.add(user.id)
    const { error } = await supabase.auth.updateUser({ data: fields })
    if (error) console.error('Attribution attach failed:', error)
  } catch (err) {
    console.error('Attribution attach failed:', err)
  }
}

export function useAuth() {
  const [user, setUser] = useState<User | null>(BYPASS_AUTH ? DEV_USER : null)
  const [loading, setLoading] = useState(!BYPASS_AUTH)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let mounted = true
    let revision = 0

    if (BYPASS_AUTH) {
      logAuthBypassWarning('useAuth bootstrap')
      setUser(DEV_USER)
      setError(null)
      setLoading(false)
      return () => {
        mounted = false
      }
    }

    // Bootstrap fires several auth events for the same session (INITIAL_SESSION,
    // SIGNED_IN, plus the getSession fallback below). Revalidating every one
    // multiplies cross-region getUser round trips and is what kept the
    // "Loading Evater" screen up for tens of seconds on deep-link loads, so
    // each access token is validated server-side at most once per page load.
    let lastValidatedToken: string | null = null

    // A stalled network call must not hold the loading screen forever: fall
    // back to the retryable error state instead.
    const VALIDATION_TIMEOUT_MS = 15000
    const validateWithTimeout = () =>
      Promise.race([
        validateSessionUser(),
        new Promise<never>((_, reject) =>
          setTimeout(() => reject(new Error('auth validation timeout')), VALIDATION_TIMEOUT_MS)
        ),
      ])

    const applySession = async (hasSession: boolean, accessToken?: string | null) => {
      const current = ++revision
      if (!hasSession) {
        lastValidatedToken = null
        if (mounted) { setUser(null); setError(null); setLoading(false) }
        return
      }
      if (accessToken && lastValidatedToken === accessToken) {
        if (mounted && current === revision) setLoading(false)
        return
      }
      if (mounted) setLoading(true)
      try {
        const result = await validateWithTimeout()
        if (mounted && current === revision) {
          if (result.user && accessToken) lastValidatedToken = accessToken
          setUser(result.user)
          void attachOAuthAttribution(result.user)
          setError(result.error)
        }
      } catch {
        if (mounted && current === revision) {
          setUser(null)
          setError('Authentication service unavailable')
        }
      } finally {
        if (mounted && current === revision) setLoading(false)
      }
    }

    // SDK auth callbacks run under its session lock. Schedule validation outside
    // that callback so getUser cannot deadlock. Revision checks discard late
    // validation after sign-out, account changes, or unmount.
    const timers = new Set<ReturnType<typeof setTimeout>>()
    const { data: { subscription } } = supabase.auth.onAuthStateChange(
      (_event: AuthChangeEvent, session: Session | null) => {
        ++revision
        if (!session) {
          lastValidatedToken = null
          if (mounted) { setUser(null); setError(null); setLoading(false) }
          return
        }
        if (mounted) setLoading(true)
        const expected = revision
        const timer = setTimeout(() => {
          timers.delete(timer)
          if (mounted && revision === expected) void applySession(true, session.access_token)
        }, 0)
        timers.add(timer)
      }
    )

    // Missing local config must not keep public routes in a loading state.
    if (!supabaseConfigured) {
      setLoading(false)
    } else {
      const initialRevision = revision
      void supabase.auth.getSession().then(({ data, error: sessionError }: { data: { session: Session | null }; error: AuthError | null }) => {
        if (!mounted || revision !== initialRevision) return
        if (sessionError) {
          setError('Failed to initialize authentication')
          setLoading(false)
        } else {
          void applySession(Boolean(data.session), data.session?.access_token)
        }
      }).catch(() => {
        if (mounted && revision === initialRevision) {
          setError('Authentication service unavailable')
          setLoading(false)
        }
      })
    }

    return () => {
      mounted = false
      ++revision
      timers.forEach(clearTimeout)
      subscription.unsubscribe()
    }
  }, [])

  const signUp = async (
    email: string,
    password: string,
    signUpData?: Record<string, unknown>,
  ) => {
    if (BYPASS_AUTH) {
      logAuthBypassWarning('signUp noop')
      setUser(DEV_USER)
      return { data: { user: DEV_USER }, error: null }
    }
    try {
      const { data, error } = await supabase.auth.signUp({
        email,
        password,
        options: {
          ...(signUpData ? { data: signUpData } : {}),
          ...(authReturn(window.location.search) !== '/home' ? { emailRedirectTo: window.location.origin + authReturn(window.location.search) } : {}),
        },
      })
      return { data, error }
    } catch (err) {
      console.error('Sign up error:', err)
      return { data: null, error: { message: 'Sign up failed' } }
    }
  }

  const signIn = async (email: string, password: string) => {
    if (BYPASS_AUTH) {
      logAuthBypassWarning('signIn noop')
      setUser(DEV_USER)
      return { data: { user: DEV_USER }, error: null }
    }
    try {
      const { data, error } = await supabase.auth.signInWithPassword({
        email,
        password,
      })
      return { data, error }
    } catch (err) {
      console.error('Sign in error:', err)
      return { data: null, error: { message: 'Sign in failed' } }
    }
  }

  const signInWithGoogle = async () => {
    if (BYPASS_AUTH) {
      logAuthBypassWarning('signInWithGoogle noop')
      setUser(DEV_USER)
      return { data: { user: DEV_USER }, error: null }
    }
    try {
      const { data, error } = await supabase.auth.signInWithOAuth({
        provider: 'google',
        options: {
          redirectTo: window.location.origin + authReturn(window.location.search)
        }
      })
      return { data, error }
    } catch (err) {
      console.error('Google sign in error:', err)
      return { data: null, error: { message: 'Google sign in failed' } }
    }
  }

  const signOut = async () => {
    if (BYPASS_AUTH) {
      logAuthBypassWarning('signOut noop')
      setUser(DEV_USER)
      return { error: null }
    }
    try {
      const { error } = await signOutSession()
      return { error }
    } catch (err) {
      console.error('Sign out error:', err)
      return { error: { message: 'Sign out failed' } }
    }
  }

  return {
    user,
    loading,
    error,
    signUp,
    signIn,
    signInWithGoogle,
    signOut,
  }
}
