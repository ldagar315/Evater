import { describe, expect, it } from 'vitest'
import { attributionParts } from './SourceAttribution'

describe('attributionParts', () => {
  it('keeps the full notice and links licence and source', () => {
    const text = 'Siyavula Education, CC BY 4.0. Changed by Evater: coefficient matching. Licence: https://creativecommons.org/licenses/by/4.0/ Source: https://www.siyavula.com/read.'
    const parts = attributionParts(text)
    expect(parts.filter(p => p.href).map(p => [p.text, p.href])).toEqual([
      ['Licence', 'https://creativecommons.org/licenses/by/4.0/'], ['Source', 'https://www.siyavula.com/read'],
    ])
    expect(parts.map(p => p.text).join(' ')).toContain('Changed by Evater')
  })
  it('never links non-https URLs and keeps plain NCERT text intact', () => {
    expect(attributionParts('Licence: http://evil.example/x').every(p => !p.href)).toBe(true)
    expect(attributionParts('NCERT Class 10 Science, Chapter 1')).toEqual([{ text: 'NCERT Class 10 Science, Chapter 1' }])
  })
})
