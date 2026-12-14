import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({ search: '' }))

vi.mock('react-router-dom', () => ({
  useNavigate: () => () => {},
  useLocation: () => ({ pathname: '/practice', search: state.search }),
  Link: ({ to, children, ...props }: any) => <a href={to} {...props}>{children}</a>,
}))
vi.mock('../contexts/AuthContext', () => ({ useAuthContext: () => ({ user: { id: 'synthetic-local-user' } }) }))
vi.mock('../contexts/AppStateContext', () => ({ useAppState: () => ({ setLatestPracticeResult: () => {} }) }))
vi.mock('../components/layout/Header', () => ({ Header: () => null }))
vi.mock('../components/layout/Footer', () => ({ Footer: () => null }))
vi.mock('../components/practice/ChapterConceptLinks', () => ({ ChapterConceptLinks: () => null }))
vi.mock('../lib/api', () => ({
  CLASS8_SCIENCE_CHAPTER1_ID: '22222222-2222-4222-8222-222222222222',
  createQuestionBankTest: vi.fn(),
  createQuestionBankReviewTest: vi.fn(),
  getQuestionBankChapters: vi.fn().mockResolvedValue([]),
  getPracticeTarget: vi.fn().mockResolvedValue(null),
  flagQuestionBankQuestion: vi.fn(),
  submitQuestionBankBlock: vi.fn(),
}))

import { QuestionBankPracticePage } from './QuestionBankPracticePage'
import { PRACTICE_GRADES } from '../lib/chapterPracticeTarget'

function render(search = '') {
  state.search = search
  return renderToStaticMarkup(<QuestionBankPracticePage />)
}

function gradeButtons(html: string) {
  return [...html.matchAll(/aria-pressed="(true|false)"[^>]*>Class (\d+)</g)].map((match) => ({
    grade: match[2],
    pressed: match[1] === 'true',
  }))
}

describe('practice class picker', () => {
  beforeEach(() => { state.search = '' })

  it('offers classes 6 to 10 and defaults to Class 8 on a plain /practice', () => {
    const html = render()
    expect(gradeButtons(html)).toEqual(PRACTICE_GRADES.map((grade) => ({ grade: String(grade), pressed: grade === 8 })))
    expect(html).toContain('Set up a short session for Class 8.')
  })

  it('keeps a verified Class 10 chapter link on Class 10', () => {
    const html = render('?subject=mathematics&chapterNumber=4&grade=10')
    expect(gradeButtons(html)).toEqual(PRACTICE_GRADES.map((grade) => ({ grade: String(grade), pressed: grade === 10 })))
    expect(html).toContain('Set up a short session for Class 10.')
  })

  it('restores the class and subject a student picked from the URL', () => {
    const html = render('?grade=9&subject=mathematics')
    expect(gradeButtons(html)).toEqual(PRACTICE_GRADES.map((grade) => ({ grade: String(grade), pressed: grade === 9 })))
    expect(html).toContain('Set up a short session for Class 9.')
    expect(/aria-pressed="true"[^>]*>(?:(?!<\/button>)[\s\S])*?Mathematics[\s\S]*?<\/button>/.test(html)).toBe(true)
  })
})
