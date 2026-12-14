export type ChapterPracticeTarget = { subject: 'science' | 'mathematics'; chapterNumber: number; grade?: 10 }

export const PRACTICE_GRADE_DEFAULT = 8

/** Classes the setup screen lets a student pick. Chapter links stay grade-explicit. */
export const PRACTICE_GRADES = [6, 7, 8, 9, 10] as const
export type PracticeGrade = (typeof PRACTICE_GRADES)[number]

export function isPracticeGrade(value: number): value is PracticeGrade {
  return (PRACTICE_GRADES as readonly number[]).includes(value)
}

/** A separate setup-only intent. Never interpret a broken concept URL as chapter practice. */
export function parseChapterPracticeTarget(search: string): ChapterPracticeTarget | null {
  const params = new URLSearchParams(search)
  // Class 8 keeps the original two-parameter contract. Class 10 is explicit: grade=10 and nothing else.
  const gradeParam = params.get('grade')
  const withGrade = gradeParam !== null
  if (withGrade && (gradeParam !== '10' || params.getAll('grade').length !== 1)) return null
  if (params.size !== (withGrade ? 3 : 2) || [...params.keys()].some(k => !['subject', 'chapterNumber', 'grade'].includes(k))) return null
  const subject = params.get('subject')
  const number = params.get('chapterNumber') || ''
  if ((subject !== 'science' && subject !== 'mathematics') || !/^[1-9][0-9]?$/.test(number)) return null
  if (params.getAll('subject').length !== 1 || params.getAll('chapterNumber').length !== 1) return null
  const chapterNumber = Number(number)
  if (chapterNumber > (subject === 'science' ? 13 : 14)) return null
  return withGrade ? { subject, chapterNumber, grade: 10 } : { subject, chapterNumber }
}

export function chapterPracticeHref(target: ChapterPracticeTarget): string {
  const query: Record<string, string> = { subject: target.subject, chapterNumber: String(target.chapterNumber) }
  if (target.grade === 10) query.grade = '10'
  return '/practice?' + new URLSearchParams(query).toString()
}

/** Require one live catalog match. Missing/duplicate chapter numbers must not pick a default. */
export function resolveChapterPracticeTarget<T extends { id: string; sequence_number: number }>(
  target: ChapterPracticeTarget, subject: string, chapters: T[],
): T | null {
  if (subject !== target.subject) return null
  const matches = chapters.filter(chapter => chapter.sequence_number === target.chapterNumber)
  return matches.length === 1 ? matches[0] : null
}
