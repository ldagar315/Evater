import { ArrowUpRight, BookOpen, Clock, FileText } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { Footer } from '../components/layout/Footer'
import { Seo } from '../components/seo/Seo'
import { dailyPaperPath, formatPaperDate, getDailyPaper } from '../data/dailyPapers'
import { attributionFields } from '../lib/attribution'
import { isDueOn } from '../lib/dailyPaperDate'
import { chapterGuidePaths, chapterPaperPathOrNull } from '../data/dailyPaperGuides'
import { NotFoundPage } from './NotFoundPage'

const buttonFocus = 'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary-700'

export function DailyPaperPublicPage() {
  const { paperSlug } = useParams()
  const paper = getDailyPaper(paperSlug)

  // A paper dated after today in India does not exist publicly yet.
  if (!paper || !isDueOn(paper.date)) return <NotFoundPage />

  const prettyDate = formatPaperDate(paper.date)
  const guidePath = chapterGuidePaths[paper.chapterSlug]
  const chapterPath = chapterPaperPathOrNull(paper.subject, paper.chapterSlug)
  const practicePath = `/practice?subject=${encodeURIComponent(paper.subject.toLowerCase())}`
  // Carry the campaign that brought this reader through to the graded paper, so
  // a signup that starts on a paper page can still be traced back to its link.
  const campaignQuery = new URLSearchParams(attributionFields()).toString()
  const gradedPaperPath = campaignQuery ? `/papers/today?${campaignQuery}` : '/papers/today'
  const objectiveCount = paper.questions.filter((question) => question.type === 'objective').length
  const writtenCount = paper.questions.length - objectiveCount
  const heading = `Class ${paper.classLevel} ${paper.subject} daily paper, ${prettyDate}`

  return (
    <div className="min-h-screen bg-cream">
      <Seo
        title={`${heading}: ${paper.chapterTitle} | Evater`}
        description={`A free Class ${paper.classLevel} ${paper.subject} practice paper on ${paper.chapterTitle}, published ${prettyDate}. ${paper.questions.length} questions, ${paper.marks} marks, ${paper.minutes} minutes. Answers are not shown on this page.`}
        path={dailyPaperPath(paper)}
        type="article"
        publishedTime={paper.date}
        modifiedTime={paper.date}
        jsonLd={[
          {
            '@context': 'https://schema.org',
            '@type': 'BreadcrumbList',
            itemListElement: [
              { '@type': 'ListItem', position: 1, name: 'Class 8 sample papers', item: 'https://evater.xyz/papers/' },
              { '@type': 'ListItem', position: 2, name: 'Daily papers', item: 'https://evater.xyz/papers/daily/' },
              { '@type': 'ListItem', position: 3, name: heading, item: `https://evater.xyz${dailyPaperPath(paper)}` },
            ],
          },
          {
            '@context': 'https://schema.org',
            '@type': 'LearningResource',
            name: heading,
            description: `Class ${paper.classLevel} ${paper.subject} practice paper on ${paper.chapterTitle}, published ${prettyDate}.`,
            url: `https://evater.xyz${dailyPaperPath(paper)}`,
            learningResourceType: 'Practice problems',
            educationalLevel: `Class ${paper.classLevel}`,
            teaches: paper.chapterTitle,
            inLanguage: 'en',
            isAccessibleForFree: true,
            datePublished: paper.date,
          },
        ]}
      />
      <Header />
      <main className="mx-auto w-full max-w-3xl px-4 py-10 sm:px-6">
        <nav aria-label="Breadcrumb" className="text-xs font-semibold text-neutral-500">
          <Link to="/papers" className="hover:text-primary-700">Class 8 sample papers</Link>
          <span className="mx-2">/</span>
          <Link to="/papers/daily" className="hover:text-primary-700">Daily papers</Link>
        </nav>

        <p className="mt-6 text-xs font-bold uppercase tracking-wide text-primary-700">
          Evater daily paper · {prettyDate}
        </p>
        <h1 className="mt-2 text-2xl font-bold text-dark sm:text-3xl">
          Class {paper.classLevel} {paper.subject}: {paper.chapterTitle}
        </h1>
        <p className="mt-3 text-base leading-7 text-neutral-600">
          The Evater paper for {prettyDate}. It is free to attempt, needs no account, and takes about {paper.minutes} minutes.
          The answers are not on this page: attempt the questions first, then check them in practice.
        </p>

        <dl className="mt-6 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
          <div className="rounded-xl border border-neutral-200 bg-white px-3 py-2">
            <dt className="text-[11px] font-bold uppercase tracking-wide text-neutral-500">Published</dt>
            <dd className="mt-1 font-semibold text-dark">{prettyDate}</dd>
          </div>
          <div className="rounded-xl border border-neutral-200 bg-white px-3 py-2">
            <dt className="text-[11px] font-bold uppercase tracking-wide text-neutral-500">Questions</dt>
            <dd className="mt-1 font-semibold text-dark">{paper.questions.length}</dd>
          </div>
          <div className="rounded-xl border border-neutral-200 bg-white px-3 py-2">
            <dt className="text-[11px] font-bold uppercase tracking-wide text-neutral-500">Marks</dt>
            <dd className="mt-1 font-semibold text-dark">{paper.marks}</dd>
          </div>
          <div className="rounded-xl border border-neutral-200 bg-white px-3 py-2">
            <dt className="text-[11px] font-bold uppercase tracking-wide text-neutral-500">Time</dt>
            <dd className="mt-1 font-semibold text-dark">{paper.minutes} min</dd>
          </div>
        </dl>

        <section aria-labelledby="before-you-start" className="mt-8 rounded-2xl border border-primary-100 bg-primary-50 p-5">
          <h2 id="before-you-start" className="text-lg font-bold text-dark">Before you start</h2>
          <p className="mt-2 text-sm leading-7 text-neutral-700">
            This paper covers <strong>{paper.chapterTitle}</strong> from the Class {paper.classLevel} {paper.subject} syllabus. It has {objectiveCount} one-mark questions and {writtenCount} written
            questions worth {paper.marks - objectiveCount} marks between them. Keep a pencil and rough paper: the written questions
            want working, not just an answer.
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <Link
              to={practicePath}
              className={`inline-flex min-h-12 items-center gap-2 rounded-xl bg-primary-700 px-5 py-3 text-sm font-bold text-white hover:bg-primary-800 ${buttonFocus}`}
            >
              Start practice on this chapter <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </Link>
            {chapterPath && (
              <Link
                to={chapterPath}
                className={`inline-flex min-h-12 items-center gap-2 rounded-xl border border-primary-200 bg-white px-5 py-3 text-sm font-bold text-primary-800 hover:border-primary-300 ${buttonFocus}`}
              >
                <FileText className="h-4 w-4" aria-hidden="true" /> Printable chapter paper
              </Link>
            )}
            {guidePath && (
              <Link
                to={guidePath}
                className={`inline-flex min-h-12 items-center gap-2 rounded-xl border border-primary-200 bg-white px-5 py-3 text-sm font-bold text-primary-800 hover:border-primary-300 ${buttonFocus}`}
              >
                <BookOpen className="h-4 w-4" aria-hidden="true" /> Read the chapter guide
              </Link>
            )}
          </div>
          <p className="mt-3 flex items-center gap-2 text-xs text-neutral-500">
            <Clock className="h-4 w-4" aria-hidden="true" /> Answers are held back on this page. Practice marks them for you.
          </p>
        </section>

        <section aria-labelledby="questions" className="mt-10">
          <h2 id="questions" className="text-xl font-bold text-dark">The questions</h2>
          <ol className="mt-4 space-y-5">
            {paper.questions.map((question) => (
              <li key={question.position} className="rounded-2xl border border-neutral-200 bg-white p-5">
                <div className="flex items-center justify-between gap-3 text-[11px] font-bold uppercase tracking-wide text-neutral-500">
                  <span>Question {question.position}</span>
                  <span>{question.marks} {question.marks === 1 ? 'mark' : 'marks'}</span>
                </div>
                <p className="mt-2 text-base font-semibold leading-7 text-dark">{question.text}</p>
                {question.options && question.options.length > 0 ? (
                  <ul className="mt-3 space-y-2">
                    {question.options.map((option) => (
                      <li key={option.id} className="flex gap-3 rounded-lg border border-neutral-200 px-3 py-2 text-sm text-neutral-700">
                        <span className="font-bold text-neutral-500">{option.id}</span>
                        <span>{option.text}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs text-neutral-500">Written answer. Show your working.</p>
                )}
              </li>
            ))}
          </ol>
        </section>

        <section aria-labelledby="attempt-this" className="mt-8 rounded-2xl border border-primary-200 bg-primary-50 p-6">
          <h2 id="attempt-this" className="text-lg font-bold text-dark">Attempt this paper and get it marked</h2>
          <p className="mt-2 text-sm leading-7 text-neutral-700">
            The same {paper.questions.length} questions, marked as soon as you submit, with feedback on every answer and
            the marks for each one. It takes about {paper.minutes} minutes and needs no account.
          </p>
          <Link
            to={gradedPaperPath}
            className={`mt-4 inline-flex min-h-12 items-center gap-2 rounded-xl bg-primary-700 px-5 py-3 text-sm font-bold text-white hover:bg-primary-800 ${buttonFocus}`}
          >
            Open today&apos;s paper <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
          </Link>
        </section>

        <section aria-labelledby="more-papers" className="mt-10 border-t border-neutral-200 pt-6">
          <h2 id="more-papers" className="text-lg font-bold text-dark">More daily papers</h2>
          <p className="mt-2 text-sm leading-7 text-neutral-600">
            Every paper Evater publishes stays here by date. <Link to="/papers/daily" className="font-semibold text-primary-700 hover:underline">See all daily papers</Link>,
            or browse the printable <Link to="/papers" className="font-semibold text-primary-700 hover:underline">Class 8 paper shelf</Link>.
          </p>
        </section>
      </main>
      <Footer />
    </div>
  )
}
