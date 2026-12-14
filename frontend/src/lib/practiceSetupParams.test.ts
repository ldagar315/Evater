import { describe, expect, it } from 'vitest'
import { parsePracticeSetup, practiceSetupHref } from './practiceSetupParams'

describe('practice setup URL', () => {
  it('reads a class and subject a student picked', () => {
    expect(parsePracticeSetup('?grade=10&subject=mathematics')).toEqual({ grade: 10, subject: 'mathematics' })
    expect(parsePracticeSetup('?grade=6')).toEqual({ grade: 6, subject: null })
    expect(parsePracticeSetup('?subject=science')).toEqual({ grade: 8, subject: 'science' })
  })

  it('roundtrips through the href helper', () => {
    for (const grade of [6, 7, 8, 9, 10]) {
      const href = practiceSetupHref(grade, 'science')
      expect(parsePracticeSetup(href.slice(href.indexOf('?')))).toEqual({ grade, subject: 'science' })
    }
  })

  it('leaves chapter and concept links alone', () => {
    expect(parsePracticeSetup('')).toBeNull()
    expect(parsePracticeSetup('?subject=mathematics&chapterNumber=4&grade=10')).toBeNull()
    expect(parsePracticeSetup('?subject=science&chapter=abc&concept=def')).toBeNull()
  })

  it('rejects classes outside 6 to 10 and unknown subjects', () => {
    for (const query of ['?grade=5', '?grade=11', '?grade=8.5', '?grade=eight', '?grade=10&grade=9', '?subject=english', '?subject=mathematics&subject=science']) {
      expect(parsePracticeSetup(query), query).toBeNull()
    }
  })
})
