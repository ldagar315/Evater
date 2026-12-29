import { useEffect, useMemo, useState } from 'react'
import { Loader2, CheckCircle2, XCircle } from 'lucide-react'
import { apiFetch, MODAL_API_URL } from '../lib/api'

type PaperQuestion = {
  id: string
  position: number
  section: string
  question_type: 'objective' | 'short' | 'long' | 'case'
  question_text: string
  options_json?: { id: string; text: string }[] | null
  marks: number
}

type Paper = {
  id: string
  slug: string
  title: string
  class_level: number
  subject: string
  publish_date: string
  duration_minutes: number
  total_marks: number
}

type QuestionMark = {
  question_id: string
  awarded: number
  max_marks: number
  feedback: string
  criteria_hit: { criterion: string; met: boolean }[]
}

type MarkedPaper = {
  submission_id: string
  awarded_marks: number
  total_marks: number
  marks: QuestionMark[]
}

export function DailyPaperPage() {
  const [paper, setPaper] = useState<Paper | null>(null)
  const [questions, setQuestions] = useState<PaperQuestion[]>([])
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [answers, setAnswers] = useState<Record<string, string>>({})
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [result, setResult] = useState<MarkedPaper | null>(null)
  const [restoredAt, setRestoredAt] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const response = await apiFetch(`${MODAL_API_URL}/api/v1/sample-papers/today`)
        if (!response.ok) throw new Error(`Could not load today's paper (${response.status})`)
        const data = await response.json()
        if (cancelled) return
        setPaper(data.paper ?? null)
        setQuestions(data.questions ?? [])
        // A reload must not wipe a marked attempt. If this student already
        // submitted today's paper, bring the answers and marks back and say so.
        if (data.paper?.id) {
          const saved = await apiFetch(`${MODAL_API_URL}/api/v1/sample-papers/${data.paper.id}/submission`)
          if (saved.ok) {
            const savedBody = await saved.json()
            const previous = savedBody?.submission
            if (previous && !cancelled) {
              setAnswers(previous.answers ?? {})
              const submittedAt = previous.submitted_at
                ? new Date(previous.submitted_at).toLocaleString('en-IN', {
                    day: 'numeric',
                    month: 'short',
                    year: 'numeric',
                    hour: 'numeric',
                    minute: '2-digit',
                    timeZone: 'Asia/Kolkata',
                  })
                : 'earlier today'
              setRestoredAt(submittedAt)
              setResult({
                submission_id: previous.submission_id,
                awarded_marks: previous.awarded_marks,
                total_marks: previous.total_marks,
                marks: previous.marks ?? [],
              })
            }
          }
        }
      } catch (error) {
        if (!cancelled) setLoadError(error instanceof Error ? error.message : 'Could not load the paper.')
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    void load()
    return () => {
      cancelled = true
    }
  }, [])

  const marksByQuestion = useMemo(() => {
    const map = new Map<string, QuestionMark>()
    for (const mark of result?.marks ?? []) map.set(mark.question_id, mark)
    return map
  }, [result])

  const answeredCount = questions.filter((question) => (answers[question.id] ?? '').trim().length > 0).length

  const setAnswer = (questionId: string, value: string) => {
    setAnswers((current) => ({ ...current, [questionId]: value }))
  }

  const submit = async () => {
    if (!paper || submitting || answeredCount === 0) return
    setSubmitting(true)
    setSubmitError(null)
    try {
      const response = await apiFetch(`${MODAL_API_URL}/api/v1/sample-papers/${paper.id}/submit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ answers }),
      })
      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        throw new Error(body.detail || `Could not mark the paper (${response.status})`)
      }
      const marked: MarkedPaper = await response.json()
      setResult(marked)
      window.scrollTo({ top: 0, behavior: 'smooth' })
    } catch (error) {
      setSubmitError(error instanceof Error ? error.message : 'Could not mark the paper.')
    } finally {
      setSubmitting(false)
    }
  }

  if (loading) {
    return (
      <main className="mx-auto flex min-h-[60vh] max-w-3xl items-center justify-center px-4">
        <Loader2 className="h-6 w-6 animate-spin text-primary-600" aria-hidden="true" />
      </main>
    )
  }

  if (loadError) {
    return (
      <main className="mx-auto max-w-3xl px-4 py-16">
        <h1 className="text-2xl font-bold text-dark">Today&apos;s paper could not load</h1>
        <p className="mt-3 text-neutral-600">{loadError}</p>
      </main>
    )
  }

  if (!paper) {
    return (
      <main className="mx-auto max-w-3xl px-4 py-16">
        <h1 className="text-2xl font-bold text-dark">No paper today</h1>
        <p className="mt-3 text-neutral-600">The next paper goes up tomorrow morning.</p>
      </main>
    )
  }

  return (
    <main className="mx-auto max-w-3xl px-4 py-10 pb-24 sm:py-14 sm:pb-20">
      <section className="rounded-3xl border border-neutral-100 bg-white p-6 shadow-sm sm:p-8">
        <p className="text-sm font-semibold uppercase tracking-[0.16em] text-primary-600">
          {result ? 'Marked paper' : "Today's paper"}
        </p>
        <h1 className="mt-3 text-3xl font-bold text-dark sm:text-4xl">{paper.title}</h1>
        <p className="mt-3 text-neutral-600">
          {questions.length} questions · {paper.total_marks} marks · about {paper.duration_minutes} minutes. Answer what
          you can, submit, and every answer comes back marked with what earned the marks.
        </p>
        {restoredAt && result && (
          <div className="mt-6 rounded-2xl border border-amber-200 bg-amber-50 px-5 py-4">
            <p className="text-sm font-semibold text-amber-900">Restored attempt</p>
            <p className="mt-1 text-sm leading-6 text-amber-900">
              You already submitted this paper, on {restoredAt}. Your saved answers and marks are back on this page
              rather than a fresh blank paper.
            </p>
          </div>
        )}
        {result && (
          <div className="mt-6 rounded-2xl bg-primary-50 px-5 py-4">
            <p className="text-3xl font-bold text-primary-700">
              {result.awarded_marks}/{result.total_marks}
            </p>
            <p className="mt-1 text-sm font-semibold text-primary-700">
              {Math.round((result.awarded_marks / Math.max(result.total_marks, 1)) * 100)}% · marked just now
            </p>
          </div>
        )}
      </section>

      <ol className="mt-6 space-y-4">
        {questions.map((question) => {
          const mark = marksByQuestion.get(question.id)
          return (
            <li key={question.id} className="rounded-2xl border border-neutral-200 bg-white p-5 sm:p-6">
              <div className="flex items-start justify-between gap-4">
                <p className="text-sm font-bold uppercase tracking-[0.08em] text-neutral-500">
                  Question {question.position} · {question.marks} {question.marks === 1 ? 'mark' : 'marks'}
                </p>
                {mark && (
                  <span
                    className={`shrink-0 rounded-full px-3 py-1 text-xs font-bold ${
                      mark.awarded === mark.max_marks
                        ? 'bg-emerald-50 text-emerald-700'
                        : mark.awarded > 0
                          ? 'bg-amber-50 text-amber-700'
                          : 'bg-rose-50 text-rose-700'
                    }`}
                  >
                    {mark.awarded}/{mark.max_marks}
                  </span>
                )}
              </div>
              <p className="mt-2 text-base font-semibold text-dark">{question.question_text}</p>

              {question.question_type === 'objective' ? (
                <div className="mt-4 space-y-2">
                  {(question.options_json ?? []).map((option) => {
                    const selected = answers[question.id] === option.id
                    return (
                      <button
                        key={option.id}
                        type="button"
                        disabled={Boolean(result)}
                        onClick={() => setAnswer(question.id, option.id)}
                        className={`flex w-full items-start gap-3 rounded-xl border px-4 py-3 text-left transition-colors ${
                          selected
                            ? 'border-primary-500 bg-primary-50 text-dark'
                            : 'border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50'
                        } disabled:cursor-default`}
                      >
                        <span className="font-bold">{option.id}</span>
                        <span>{option.text}</span>
                      </button>
                    )
                  })}
                </div>
              ) : (
                <textarea
                  value={answers[question.id] ?? ''}
                  onChange={(event) => setAnswer(question.id, event.target.value)}
                  disabled={Boolean(result)}
                  rows={4}
                  placeholder="Write your answer here"
                  className="mt-4 w-full rounded-xl border border-neutral-200 px-4 py-3 text-base text-dark focus:border-primary-500 focus:outline-none focus:ring-2 focus:ring-primary-200 disabled:bg-neutral-50"
                />
              )}

              {mark && (
                <div className="mt-4 rounded-xl bg-neutral-50 p-4">
                  <div className="flex items-start gap-2">
                    {mark.awarded === mark.max_marks ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
                    ) : (
                      <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" aria-hidden="true" />
                    )}
                    <p className="text-sm leading-6 text-neutral-700">{mark.feedback}</p>
                  </div>
                  {mark.criteria_hit.length > 0 && (
                    <ul className="mt-3 space-y-1">
                      {mark.criteria_hit.map((criterion) => (
                        <li key={criterion.criterion} className="flex items-start gap-2 text-xs leading-5">
                          <span className={criterion.met ? 'text-emerald-600' : 'text-neutral-400'}>
                            {criterion.met ? '✓' : '✗'}
                          </span>
                          <span className={criterion.met ? 'text-neutral-700' : 'text-neutral-500'}>
                            {criterion.criterion}
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </li>
          )
        })}
      </ol>

      {!result && answeredCount === 0 && (
        <p className="mt-6 rounded-2xl border border-neutral-200 bg-white p-4 text-sm text-neutral-600">
          Answer at least one question to submit the paper. Your marks appear here as soon as you submit.
        </p>
      )}

      {!result && answeredCount > 0 && (
        <div className="sticky bottom-4 mt-6 rounded-2xl border border-neutral-200 bg-white p-4 shadow-lg">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <p className="text-sm text-neutral-600">
              {answeredCount} of {questions.length} answered
            </p>
            <button
              type="button"
              onClick={submit}
              disabled={submitting || answeredCount === 0}
              className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl bg-primary-600 px-6 py-3 font-semibold text-white shadow-sm transition-colors hover:bg-primary-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
              {submitting ? 'Marking your answers' : 'Submit and get marked'}
            </button>
          </div>
          {submitError && (
            <p className="mt-2 text-sm text-rose-700" role="alert">
              {submitError}
            </p>
          )}
        </div>
      )}
    </main>
  )
}
