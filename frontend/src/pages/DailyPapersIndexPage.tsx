import { Link } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { Footer } from '../components/layout/Footer'
import { Seo } from '../components/seo/Seo'
import { dailyPaperPath, dailyPapers, formatPaperDate } from '../data/dailyPapers'
import { chapterGuidePaths, chapterPaperPathOrNull } from '../data/dailyPaperGuides'
import { isDueOn } from '../lib/dailyPaperDate'

export function DailyPapersIndexPage() {
  const due = dailyPapers.filter((paper) => isDueOn(paper.date))
  const byDate = [...due].sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0))

  const byChapter = new Map<string, typeof due>()
  for (const paper of byDate) {
    const key = `${paper.subject} · ${paper.chapterTitle}`
    const list = byChapter.get(key) || []
    list.push(paper)
    byChapter.set(key, list)
  }
  const chapters = [...byChapter.entries()].sort((a, b) => a[0].localeCompare(b[0]))

  return (
    <div className="min-h-screen bg-cream">
      <Seo
        title="Class 8 daily practice papers, every day since December 2026 | Evater"
        description={`Every Evater Class 8 daily paper, ${due.length} so far, listed by date and by chapter. Free to attempt, no account needed, answers held back.`}
        path="/papers/daily"
        jsonLd={{
          '@context': 'https://schema.org',
          '@type': 'CollectionPage',
          name: 'Evater daily practice papers',
          description: 'Every Class 8 daily paper Evater has published, by date and by chapter.',
          url: 'https://evater.xyz/papers/daily/',
        }}
      />
      <Header />
      <main className="mx-auto w-full max-w-3xl px-4 py-10 sm:px-6">
        <nav aria-label="Breadcrumb" className="text-xs font-semibold text-neutral-500">
          <Link to="/papers" className="hover:text-primary-700">Class 8 sample papers</Link>
          <span className="mx-2">/</span>
          <span className="text-neutral-400">Daily papers</span>
        </nav>

        <h1 className="mt-6 text-2xl font-bold text-dark sm:text-3xl">Daily practice papers</h1>
        <p className="mt-3 text-base leading-7 text-neutral-600">
          One Class 8 paper every day, {due.length} published so far. Each one is free to attempt, needs no account, and
          keeps its answers off the page so the attempt is honest. New papers are added here on the day they publish.
        </p>

        <section aria-labelledby="by-date" className="mt-8">
          <h2 id="by-date" className="text-xl font-bold text-dark">By date</h2>
          <ul className="mt-4 divide-y divide-neutral-200 rounded-2xl border border-neutral-200 bg-white">
            {byDate.map((paper) => (
              <li key={paper.slug}>
                <Link to={dailyPaperPath(paper)} className="flex flex-col gap-1 px-5 py-4 hover:bg-neutral-50 sm:flex-row sm:items-center sm:justify-between">
                  <span className="text-sm font-semibold text-dark">{paper.title.replace(' sample paper:', ':')}</span>
                  <span className="text-xs font-bold uppercase tracking-wide text-neutral-500">
                    {formatPaperDate(paper.date)} · {paper.subject} · {paper.marks} marks
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="by-chapter" className="mt-10">
          <h2 id="by-chapter" className="text-xl font-bold text-dark">By chapter</h2>
          <div className="mt-4 space-y-6">
            {chapters.map(([key, papers]) => {
              const first = papers[0]
              const guidePath = chapterGuidePaths[first.chapterSlug]
              const firstChapterPath = chapterPaperPathOrNull(first.subject, first.chapterSlug)
              return (
                <div key={key} className="rounded-2xl border border-neutral-200 bg-white p-5">
                  <h3 className="text-base font-bold text-dark">{key}</h3>
                  <ul className="mt-3 space-y-2">
                    {papers.map((paper) => (
                      <li key={paper.slug} className="text-sm">
                        <Link to={dailyPaperPath(paper)} className="font-semibold text-primary-700 hover:underline">
                          {formatPaperDate(paper.date)}
                        </Link>
                        <span className="text-neutral-500"> · {paper.questions.length} questions · {paper.marks} marks</span>
                      </li>
                    ))}
                  </ul>
                  <p className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs font-semibold">
                    {firstChapterPath && (
                      <Link to={firstChapterPath} className="text-primary-700 hover:underline">
                        Printable chapter paper
                      </Link>
                    )}
                    {guidePath && (
                      <Link to={guidePath} className="text-primary-700 hover:underline">
                        Chapter study guide
                      </Link>
                    )}
                  </p>
                </div>
              )
            })}
          </div>
        </section>

        <section className="mt-10 border-t border-neutral-200 pt-6">
          <p className="text-sm leading-7 text-neutral-600">
            Looking for a printable paper instead? <Link to="/papers" className="font-semibold text-primary-700 hover:underline">Browse the Class 8 paper shelf</Link>,
            or <Link to="/practice" className="font-semibold text-primary-700 hover:underline">start a practice session</Link> and let Evater pick the questions.
          </p>
        </section>
      </main>
      <Footer />
    </div>
  )
}
