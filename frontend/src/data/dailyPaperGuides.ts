// Study guides that exist today, keyed by chapter slug. A daily paper links to
// its chapter guide only when one exists, so a public page never points at a
// guide that has not been written yet.
export const chapterGuidePaths: Record<string, string> = {
  'a-square-and-a-cube': '/blog/ncert-class-8-maths-square-and-cube-study-guide',
  'power-play': '/blog/ncert-class-8-maths-power-play-study-guide',
  quadrilaterals: '/blog/ncert-class-8-maths-quadrilaterals-study-guide',
  'number-play': '/blog/ncert-class-8-maths-number-play-study-guide',
  area: '/blog/ncert-class-8-maths-area-study-guide',
  'exploring-the-investigative-world-of-science': '/blog/ncert-class-8-science-investigative-world-study-guide',
  'light-mirrors-and-lenses': '/blog/ncert-class-8-science-light-mirrors-lenses-study-guide',
  'exploring-forces': '/blog/ncert-class-8-science-exploring-forces-study-guide',
  'the-invisible-living-world-beyond-our-naked-eye': '/blog/ncert-class-8-science-invisible-living-world-study-guide',
  'pressure-winds-storms-and-cyclones': '/blog/ncert-class-8-science-pressure-winds-storms-cyclones-study-guide',
  'electricity-magnetic-and-heating-effects': '/blog/ncert-class-8-science-electricity-magnetic-heating-effects-study-guide',
  'particulate-nature-of-matter': '/blog/ncert-class-8-science-particulate-nature-of-matter-study-guide',
  'nature-of-matter-elements-compounds-and-mixtures': '/blog/ncert-class-8-science-elements-compounds-mixtures-study-guide',
  'the-amazing-world-of-solutes-solvents-and-solutions': '/blog/ncert-class-8-science-solutes-solvents-solutions-density-study-guide',
  'keeping-time-with-the-skies': '/blog/ncert-class-8-science-keeping-time-skies-study-guide',
  'how-nature-works-in-harmony': '/blog/ncert-class-8-science-nature-ecosystems-harmony-study-guide',
  'our-home-earth-a-unique-life-sustaining-planet': '/blog/ncert-class-8-science-earth-life-sustaining-planet-study-guide',
  'health-the-ultimate-treasure': '/blog/ncert-class-8-science-health-ultimate-treasure-study-guide',
}

export function chapterPaperPath(subject: string, chapterSlug: string): string {
  return `/papers/class-8-${subject.toLowerCase()}-${chapterSlug}-sample-paper`
}
