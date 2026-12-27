import { authHref, authReturn } from './lib/practiceTarget'
import React, { Suspense, lazy, useEffect, useRef, useState } from 'react'
import { BrowserRouter as Router, Routes, Route, Navigate, useLocation } from 'react-router-dom'
import { ErrorBoundary } from './components/ErrorBoundary'
import { LoadingFallback } from './components/LoadingFallback'
import { Footer } from './components/layout/Footer'
import { AuthProvider, useAuthContext } from './contexts/AuthContext'
import { AppStateProvider } from './contexts/AppStateContext'
import { useProfile } from './hooks/useProfile'
import { BYPASS_AUTH } from './lib/auth/devBypass'
import { supabase } from './lib/supabase'
import { AgeConsentGate } from './components/auth/AgeConsentGate'
import { AgePrompt } from './components/auth/AgePrompt'

const LandingPage = lazy(() => import('./pages/LandingPage').then((m) => ({ default: m.LandingPage })))
const AuthPage = lazy(() => import('./pages/AuthPage').then((m) => ({ default: m.AuthPage })))
const ForgotPasswordPage = lazy(() => import('./pages/ForgotPasswordPage').then((m) => ({ default: m.ForgotPasswordPage })))
const ResetPasswordPage = lazy(() => import('./pages/ResetPasswordPage').then((m) => ({ default: m.ResetPasswordPage })))
const ProfilePage = lazy(() => import('./pages/ProfilePage').then((m) => ({ default: m.ProfilePage })))
const HomePage = lazy(() => import('./pages/HomePage').then((m) => ({ default: m.HomePage })))
const CreateTestPage = lazy(() => import('./pages/CreateTestPage').then((m) => ({ default: m.CreateTestPage })))
const ViewTestPage = lazy(() => import('./pages/ViewTestPage').then((m) => ({ default: m.ViewTestPage })))
const TakeTestPage = lazy(() => import('./pages/TakeTestPage').then((m) => ({ default: m.TakeTestPage })))
const SubmitFeedbackPage = lazy(() => import('./pages/SubmitFeedbackPage').then((m) => ({ default: m.SubmitFeedbackPage })))
const ViewFeedbackPage = lazy(() => import('./pages/ViewFeedbackPage').then((m) => ({ default: m.ViewFeedbackPage })))
const GeneralFeedbackPage = lazy(() => import('./pages/GeneralFeedbackPage').then((m) => ({ default: m.GeneralFeedbackPage })))
const MyTestsPage = lazy(() => import('./pages/MyTestsPage').then((m) => ({ default: m.MyTestsPage })))
const PreviousTestsPage = lazy(() => import('./pages/PreviousTestsPage').then((m) => ({ default: m.PreviousTestsPage })))
const PreviousFeedbacksPage = lazy(() => import('./pages/PreviousFeedbacksPage').then((m) => ({ default: m.PreviousFeedbacksPage })))
const BlogPage = lazy(() => import('./pages/BlogPage').then((m) => ({ default: m.BlogPage })))
const BlogPostPage = lazy(() => import('./pages/BlogPostPage').then((m) => ({ default: m.BlogPostPage })))
const VivaPage = lazy(() => import('./pages/VivaPage').then((m) => ({ default: m.VivaPage })))
const PapersPage = lazy(() => import('./pages/PapersPage').then((m) => ({ default: m.PapersPage })))
const PaperDetailPage = lazy(() => import('./pages/PaperDetailPage').then((m) => ({ default: m.PaperDetailPage })))
const AboutPage = lazy(() => import('./pages/AboutPage').then((m) => ({ default: m.AboutPage })))
const QuestionBankPracticePage = lazy(() => import('./pages/QuestionBankPracticePage').then((m) => ({ default: m.QuestionBankPracticePage })))
const LeaderboardPage = lazy(() => import('./pages/LeaderboardPage').then((m) => ({ default: m.LeaderboardPage })))
const DailyPaperPage = lazy(() => import('./pages/DailyPaperPage').then((m) => ({ default: m.DailyPaperPage })))
const DailyPaperPublicPage = lazy(() => import('./pages/DailyPaperPublicPage').then((m) => ({ default: m.DailyPaperPublicPage })))
const DailyPapersIndexPage = lazy(() => import('./pages/DailyPapersIndexPage').then((m) => ({ default: m.DailyPapersIndexPage })))
const LeagueInfoPage = lazy(() => import('./pages/LeagueInfoPage').then((m) => ({ default: m.LeagueInfoPage })))
const QuestionTypePreviewPage = lazy(() => import('./pages/QuestionTypePreviewPage').then((m) => ({ default: m.QuestionTypePreviewPage })))
const NotFoundPage = lazy(() => import('./pages/NotFoundPage').then((m) => ({ default: m.NotFoundPage })))
// Compile-time development guard: pending content never enters production routes/chunks.
const ReviewedContentPreviewPage = import.meta.env.DEV
  ? lazy(() => import('./pages/ReviewedContentPreviewPage').then((m) => ({ default: m.ReviewedContentPreviewPage })))
  : null

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { user, loading, error } = useAuthContext()
  const location = useLocation()
  const { profile, loading: profileLoading } = useProfile(user?.id)

  if (BYPASS_AUTH) {
    // DEV ONLY: skip protected-route checks when auth is bypassed locally
    return <>{children}</>
  }

  if (loading || profileLoading) {
    return <LoadingFallback />
  }

  if (error) {
    return (
      <div className="min-h-screen bg-cream flex items-center justify-center p-4">
        <div className="max-w-md w-full bg-white rounded-lg shadow-lg p-6 text-center">
          <h2 className="text-xl font-bold text-dark mb-2">Authentication Error</h2>
          <p className="text-neutral-600 mb-4">{error}</p>
          <button
            onClick={() => window.location.reload()}
            className="min-h-11 rounded-lg bg-primary-500 px-4 py-2 text-white transition-colors hover:bg-primary-600"
          >
            Retry
          </button>
        </div>
      </div>
    )
  }

  if (!user) {
    return <Navigate to={authHref('/auth', location.pathname + location.search)} replace />
  }

  if (!profile) {
    return <Navigate to={authHref('/profile', location.pathname + location.search)} replace />
  }

  return <>{children}</>
}

function GuestPracticeRoute({ children }: { children: React.ReactNode }) {
  const { user, loading, error } = useAuthContext()
  const location = useLocation()
  const [guestError, setGuestError] = useState<string | null>(null)
  // Once a session exists, a later auth event must not unmount the page under
  // the student: converting an anonymous session to a real account fires one,
  // and losing the review they are reading at that moment is not acceptable.
  const hasSession = useRef(false)
  if (user) hasSession.current = true

  // A visitor can practise before making an account: start an anonymous
  // session so attempts have a real auth user id, then offer to keep it.
  useEffect(() => {
    if (BYPASS_AUTH || loading || user || guestError) return
    let cancelled = false
    supabase.auth.signInAnonymously().then(({ error: anonError }: { error: { message: string } | null }) => {
      if (!cancelled && anonError) setGuestError(anonError.message)
    })
    return () => {
      cancelled = true
    }
  }, [loading, user, guestError])

  if (loading && !hasSession.current) return <LoadingFallback />
  if (user) return <>{children}</>
  if (guestError || error) {
    return <Navigate to={authHref('/auth', location.pathname + location.search)} replace />
  }
  return <LoadingFallback />
}

function AppRoutes() {
  const { user, loading, error } = useAuthContext()
  const location = useLocation()
  const isPublicRoute = location.pathname === '/' || ['/about', '/papers', '/papers/class-8-maths', '/papers/class-8-science'].includes(location.pathname.replace(/\/$/, '')) || location.pathname.startsWith('/papers/') || location.pathname === '/auth' || location.pathname.startsWith('/blog') || location.pathname === '/forgot-password' || location.pathname === '/reset-password'

  // Public pages should remain useful when auth is slow or unavailable. This is
  // especially important for the blog, which must be crawlable without a session.
  if (loading && !isPublicRoute) {
    return <LoadingFallback />
  }

  if (error && !isPublicRoute) {
    return (
      <div className="min-h-screen bg-cream flex items-center justify-center p-4">
        <div className="max-w-md w-full bg-white rounded-lg shadow-lg p-6 text-center">
          <h2 className="text-xl font-bold text-dark mb-2">Service Unavailable</h2>
          <p className="text-neutral-600 mb-4">{error}</p>
          <button
            onClick={() => window.location.reload()}
            className="min-h-11 rounded-lg bg-primary-500 px-4 py-2 text-white transition-colors hover:bg-primary-600"
          >
            Retry
          </button>
        </div>
      </div>
    )
  }

  // A Google sign-in arrives without a date of birth. Accounts created from
  // today are held at the gate until the age is declared (and, under 18, a
  // guardian's consent is recorded). Accounts that predate the gate are never
  // blocked: they get a dismissible prompt instead.
  const ageGateStart = Date.parse('2026-12-25T00:00:00+05:30')
  // An anonymous practice session is not an account, so it is never asked
  // for a date of birth and never held at the gate.
  const isAnonymous = (user as { is_anonymous?: boolean } | null)?.is_anonymous === true
  const missingAge = !!user && !isAnonymous && !user.user_metadata?.date_of_birth
  const accountStarted = user?.created_at ? Date.parse(user.created_at) : NaN
  const needsAgeGate =
    missingAge &&
    !isPublicRoute &&
    Number.isFinite(accountStarted) &&
    accountStarted >= ageGateStart
  const needsAgePrompt = missingAge && !needsAgeGate && !isPublicRoute

  if (needsAgeGate) {
    return <AgeConsentGate onDone={() => window.location.reload()} />
  }

  return (
    <div className="min-h-screen flex flex-col bg-cream">
      {needsAgePrompt && user && <AgePrompt userId={user.id} />}
      <div className="flex-1">
        <Routes>
          {/* Public routes */}
          {/* An anonymous practice session is not an account: a visitor who has
              tried one paper must still see the pitch when they type the
              domain, not a profile form. */}
          <Route path="/" element={!user || isAnonymous ? <LandingPage /> : <Navigate to="/home" replace />} />
          <Route path="/blog" element={<BlogPage />} />
          {import.meta.env.DEV && ReviewedContentPreviewPage && <Route path="/reviewed-content/:slug?" element={<ReviewedContentPreviewPage />} />}
          <Route path="/blog/:slug" element={<BlogPostPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route path="/papers" element={<PapersPage />} />
          <Route path="/papers/class-8-maths" element={<PapersPage collectionKey="maths" />} />
          <Route path="/papers/class-8-science" element={<PapersPage collectionKey="science" />} />
          <Route path="/papers/daily" element={<DailyPapersIndexPage />} />
          <Route path="/papers/daily/:paperSlug" element={<DailyPaperPublicPage />} />
          <Route path="/papers/:paperSlug" element={<PaperDetailPage />} />
          <Route path="/privacy" element={<Navigate to="/about/#privacy" replace />} />
          <Route path="/terms" element={<Navigate to="/about/#terms" replace />} />
          <Route path="/contact" element={<Navigate to="/about/" replace />} />
          <Route path="/general-feedback" element={
            <ProtectedRoute>
              <GeneralFeedbackPage />
            </ProtectedRoute>
          } />
          
          <Route path="/forgot-password" element={<ForgotPasswordPage />} />
          <Route path="/reset-password" element={<ResetPasswordPage />} />

          <Route path="/auth" element={loading ? <LoadingFallback /> : user ? <Navigate to={authReturn(location.search)} replace /> : <AuthPage />} />

          <Route path="/profile" element={user ? <ProfilePage /> : <Navigate to={authHref('/auth', authReturn(location.search))} replace />} />
              <Route path="/home" element={
                <ProtectedRoute>
                  <HomePage />
                </ProtectedRoute>
              } />
              <Route path="/create-test" element={
                <ProtectedRoute>
                  <CreateTestPage />
                </ProtectedRoute>
              } />
              <Route path="/practice" element={
                <GuestPracticeRoute>
                  <QuestionBankPracticePage />
                </GuestPracticeRoute>
              } />
              <Route path="/papers/today" element={
                <GuestPracticeRoute>
                  <DailyPaperPage />
                </GuestPracticeRoute>
              } />
              <Route path="/question-preview" element={
                <ProtectedRoute>
                  <QuestionTypePreviewPage />
                </ProtectedRoute>
              } />
              <Route path="/leaderboard" element={
                <ProtectedRoute>
                  <LeaderboardPage />
                </ProtectedRoute>
              } />
              <Route path="/leagues" element={
                <ProtectedRoute>
                  <LeagueInfoPage />
                </ProtectedRoute>
              } />
              <Route path="/my-tests" element={<ProtectedRoute><MyTestsPage /></ProtectedRoute>} />
              <Route path="/previous-tests" element={
                <ProtectedRoute>
                  <PreviousTestsPage />
                </ProtectedRoute>
              } />
              <Route path="/previous-feedbacks" element={
                <ProtectedRoute>
                  <PreviousFeedbacksPage />
                </ProtectedRoute>
              } />
              <Route path="/view-test/:testId?" element={
                <ProtectedRoute>
                  <ViewTestPage />
                </ProtectedRoute>
              } />
              <Route path="/take-test/:testId" element={
                <ProtectedRoute>
                  <TakeTestPage />
                </ProtectedRoute>
              } />
              <Route path="/submit-feedback/:testId?" element={
                <ProtectedRoute>
                  <SubmitFeedbackPage />
                </ProtectedRoute>
              } />
              <Route path="/view-feedback/:evaluationId?" element={
                <ProtectedRoute>
                  <ViewFeedbackPage />
                </ProtectedRoute>
              } />
              <Route path="/viva" element={
                <ProtectedRoute>
                  <VivaPage />
                </ProtectedRoute>
              } />
              <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </div>
      {/* Only show footer on authenticated pages */}
      {user && <Footer />}
    </div>
  )
}

function App() {
  return (
    <ErrorBoundary>
      <AuthProvider>
        <AppStateProvider>
          <Router>
            <Suspense fallback={<LoadingFallback />}>
              <AppRoutes />
            </Suspense>
          </Router>
        </AppStateProvider>
      </AuthProvider>
    </ErrorBoundary>
  )
}

export default App
