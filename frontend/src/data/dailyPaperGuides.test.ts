import { describe, it, expect } from 'vitest'
import {
  chapterGuidePaths,
  latestDailyPaperForGuide,
  latestDueDailyPaper,
  schoolToday,
} from './dailyPaperGuides'

describe('daily paper links', () => {
  it('reads the day from the school timezone, not the machine', () => {
    expect(schoolToday(new Date('2026-12-28T00:30:00+05:30'))).toBe('2026-12-28')
    expect(schoolToday(new Date('2026-12-28T20:00:00-08:00'))).toBe('2026-12-29')
  })

  it('returns the newest due paper for a chapter guide', () => {
    const now = new Date('2026-12-28T12:00:00+05:30')
    const paper = latestDailyPaperForGuide(chapterGuidePaths['exploring-forces'], now)
    expect(paper?.date).toBe('2026-12-25')
    expect(paper?.chapterSlug).toBe('exploring-forces')
  })

  it('never offers a paper dated after today', () => {
    const now = new Date('2026-12-23T12:00:00+05:30')
    expect(latestDailyPaperForGuide(chapterGuidePaths['number-play'], now)).toBeUndefined()
  })

  it('returns nothing for a guide whose chapter has no paper', () => {
    expect(latestDailyPaperForGuide('/blog/some-other-guide', new Date('2026-12-28T12:00:00+05:30'))).toBeUndefined()
  })

  it('picks the newest due paper overall', () => {
    expect(latestDueDailyPaper(new Date('2026-12-27T12:00:00+05:30'))?.date).toBe('2026-12-27')
  })
})
