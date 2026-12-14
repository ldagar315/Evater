import { PRACTICE_GRADE_DEFAULT, isPracticeGrade } from './chapterPracticeTarget'

export type PracticeSetupSubject = 'science' | 'mathematics'

const SUBJECT_IDS: readonly string[] = ['science', 'mathematics']

/**
 * Setup URLs carry only the class and subject a student picked, so a reload or a
 * return to the tab keeps them. Anything with a chapter or concept target is a
 * link and keeps its own contract.
 */
export function parsePracticeSetup(search: string): { grade: number; subject: PracticeSetupSubject | null } | null {
  const params = new URLSearchParams(search)
  const keys = [...params.keys()]
  if (keys.length === 0) return null
  if (!keys.every((key) => key === 'grade' || key === 'subject')) return null
  if (params.getAll('grade').length > 1 || params.getAll('subject').length > 1) return null

  const gradeParam = params.get('grade')
  const grade = gradeParam === null ? PRACTICE_GRADE_DEFAULT : Number(gradeParam)
  if (!Number.isInteger(grade) || !isPracticeGrade(grade)) return null

  const subjectParam = params.get('subject')
  if (subjectParam !== null && !SUBJECT_IDS.includes(subjectParam)) return null

  return { grade, subject: subjectParam === null ? null : (subjectParam as PracticeSetupSubject) }
}

export function practiceSetupHref(grade: number, subject: string): string {
  return '/practice?' + new URLSearchParams({ grade: String(grade), subject }).toString()
}
