import { unwrapTestQuestions } from './testQuestions'

// FeedbackTest.feedback rows come in two shapes:
// - merged (upload/OCR flow): { question_number, question_text, question_type,
//   maximum_marks, answer: { answer }, feedback: { max_scored, error_type,
//   explanation, next_step }, ... }
// - direct (interactive/gen flows): { question_number, explanation, max_scored,
//   error_type, next_step, answer_text? }
// Direct items carry no question text, type or marks, so pages must join them
// with the test's stored questions by question_number.
export interface NormalizedFeedbackItem {
  question_number: number
  question_text: string
  question_type: string
  maximum_marks: number
  answer_text: string | null
  answer_recorded: boolean
  max_scored: number
  error_type: string
  explanation: string
  next_step: string
}

// Interactive answers from QuestionCard: MCQ/true-false picks are stored as
// option indexes in selectedOptions, typed answers as text. Convert both to
// the plain answer text the backend grader expects.
export function interactiveAnswerText(question: any, answer: any): string {
  const selected = (answer?.selectedOptions as number[] | undefined) || []
  if (selected.length > 0) {
    const list =
      question?.question_type === 'true_false'
        ? ['True', 'False']
        : question?.options || []
    return selected
      .map((i) => {
        const opt = list[i]
        if (opt == null) return ''
        return typeof opt === 'string' ? opt : opt.text || ''
      })
      .filter(Boolean)
      .join(', ')
  }
  return answer?.text || ''
}

// Direct-feedback API items carry only grading results. Keep the submitted
// answer text on each stored item so the feedback page can show it later.
export function attachAnswersToFeedback(
  feedback: any,
  answers: Array<{ question_number: number; answer_text: string }>
): any {
  if (!Array.isArray(feedback)) return feedback
  const answerByNumber = new Map(answers.map((a) => [a.question_number, a.answer_text]))
  return feedback.map((item) =>
    item && typeof item === 'object'
      ? { ...item, answer_text: answerByNumber.get(item.question_number) ?? null }
      : item
  )
}

export function isDirectFeedbackItem(item: any): boolean {
  return (
    !!item &&
    typeof item === 'object' &&
    item.feedback == null &&
    typeof item.max_scored === 'number'
  )
}

export function questionMapFromTest(test: any): Map<number, any> {
  const map = new Map<number, any>()
  for (const q of unwrapTestQuestions(test)) {
    if (q && typeof q.question_number === 'number') map.set(q.question_number, q)
  }
  return map
}

export function normalizeFeedbackItem(
  item: any,
  questionByNumber?: Map<number, any>
): NormalizedFeedbackItem {
  if (isDirectFeedbackItem(item)) {
    const q = questionByNumber?.get(item.question_number)
    return {
      question_number: item.question_number ?? 0,
      question_text: q?.question_text || '',
      question_type: q?.question_type || '',
      maximum_marks: q?.maximum_marks ?? 0,
      answer_text:
        typeof item.answer_text === 'string' && item.answer_text.length > 0
          ? item.answer_text
          : null,
      answer_recorded: typeof item.answer_text === 'string',
      max_scored: item.max_scored ?? 0,
      error_type: item.error_type || '',
      explanation: item.explanation || '',
      next_step: item.next_step || '',
    }
  }
  const mergedAnswer = item?.answer?.answer
  return {
    question_number: item?.question_number ?? 0,
    question_text: item?.question_text || '',
    question_type: item?.question_type || '',
    maximum_marks: item?.maximum_marks ?? 0,
    answer_text: typeof mergedAnswer === 'string' && mergedAnswer.length > 0 ? mergedAnswer : null,
    answer_recorded: typeof mergedAnswer === 'string',
    max_scored: item?.feedback?.max_scored ?? 0,
    error_type: item?.feedback?.error_type || '',
    explanation: item?.feedback?.explanation || '',
    next_step: item?.feedback?.next_step || '',
  }
}
