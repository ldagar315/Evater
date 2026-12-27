import { ArrowUpRight, BookOpen, CheckCircle2, Download, FileText } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { Footer } from '../components/layout/Footer'
import { Seo } from '../components/seo/Seo'
import { useAuthContext } from '../contexts/AuthContext'
import { getPaperDetailBySlug, paperForDetail, paperPracticeHref } from '../data/paperDetails'
import { paperCollections } from '../data/paperCollections'
import { paperDetails } from '../data/paperDetails'
import { paperSamples } from '../data/paperSamples'
import { NotFoundPage } from './NotFoundPage'
import { DailyPaperPage } from './DailyPaperPage'

const chipClass = 'rounded-md bg-neutral-100 px-2 py-1 text-[11px] font-bold text-neutral-600'
const subjectChipClass = 'rounded-md bg-primary-50 px-2 py-1 text-[11px] font-bold text-primary-700'
const buttonFocus = 'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary-700'

export function PaperDetailPage() {
  const { paperSlug } = useParams()
  const detail = getPaperDetailBySlug(paperSlug)
  const { user } = useAuthContext()

  // /papers/today is the graded paper of the day, not a PDF paper. It is served
  // from this route so the daily paper needs no new top-level route.
  if (paperSlug === 'today') return <DailyPaperPage />

  if (!detail) return <NotFoundPage />

  const paper = paperForDetail(detail)
  const collection = paper.subject === 'Science' ? paperCollections.science : paperCollections.maths
  const sameSubject = paperDetails
    .map(d => ({ d, p: paperForDetail(d) }))
    .filter(({ p }) => p.subject === paper.subject)
  const at = sameSubject.findIndex(({ d }) => d.paperId === detail.paperId)
  const related = [-2, -1, 1, 2]
    .map(offset => sameSubject[(at + offset + sameSubject.length) % sameSubject.length])
    .filter((item, index, all) => item.d.paperId !== detail.paperId && all.findIndex(other => other.d.paperId === item.d.paperId) === index)
  const samples = paperSamples[detail.paperId]
  const practicePath = paperPracticeHref(paper.id)
  const jsonLd = [
    {
      '@context': 'https://schema.org',
      '@type': 'BreadcrumbList',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: 'Class 8 sample papers', item: `https://evater.xyz/papers/` },
        { '@type': 'ListItem', position: 2, name: collection.label, item: `https://evater.xyz${collection.path}` },
        { '@type': 'ListItem', position: 3, name: detail.heading, item: `https://evater.xyz${detail.path}` },
      ],
    },
    {
      '@context': 'https://schema.org',
      '@type': 'LearningResource',
      name: detail.heading,
      description: detail.seoDescription,
      url: `https://evater.xyz${detail.path}`,
      learningResourceType: 'Practice problems',
      educationalLevel: 'Class 8',
      teaches: paper.topic,
      inLanguage: 'en',
      isAccessibleForFree: true,
      provider: { '@type': 'Organization', name: 'Evater', url: 'https://evater.xyz' },
      hasPart: { '@type': 'DigitalDocument', name: `${paper.title} PDF`, url: `https://evater.xyz${paper.href}`, encodingFormat: 'application/pdf' },
    },
  ]

  return <div className="min-h-screen bg-cream text-dark">
    <Seo
      title={detail.seoTitle}
      description={detail.seoDescription}
      path={detail.path}
      keywords={[paper.title, paper.topic, `class ${paper.classLevel} ${paper.subject}`, 'sample paper', 'practice paper', 'answers', ...paper.keywords]}
      jsonLd={jsonLd}
    />
    <Header />
    <main id="paper-detail-main" className="mx-auto max-w-7xl px-4 pb-16 pt-8 sm:px-6 sm:pb-24 sm:pt-16 lg:px-8">
      <nav aria-label="Breadcrumb" className="text-xs font-semibold text-neutral-500">
        <ol className="flex flex-wrap items-center gap-1.5">
          <li><Link to="/papers/" className="hover:text-primary-700 hover:underline underline-offset-4">Class 8 sample papers</Link></li>
          <li aria-hidden="true">/</li>
          <li><Link to={collection.path} className="hover:text-primary-700 hover:underline underline-offset-4">{collection.label}</Link></li>
          <li aria-hidden="true">/</li>
          <li aria-current="page" className="text-neutral-700">{paper.format === 'mixed' ? 'Mixed-chapter paper' : paper.topic}</li>
        </ol>
      </nav>

      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="min-w-0">
          <p className="text-xs font-bold uppercase tracking-[0.16em] text-primary-700">Evater · Class {paper.classLevel} {paper.subject}</p>
          <h1 className="mt-3 text-3xl font-extrabold leading-tight tracking-tight sm:text-4xl">{detail.heading}</h1>
          <p className="mt-5 max-w-2xl text-base leading-7 text-neutral-600">{detail.intro}</p>
          <div className="mt-5 flex flex-wrap gap-2">
            <span className={chipClass}>Class {paper.classLevel}</span>
            <span className={subjectChipClass}>{paper.subject}</span>
            <span className={chipClass}>{paper.format === 'mixed' ? 'Mixed chapters' : 'Chapter paper'}</span>
            <span className={chipClass}>{paper.questions} questions</span>
            <span className={chipClass}>{paper.marks} marks</span>
            <span className={chipClass}>{paper.minutes} min suggested</span>
          </div>

          <div className="mt-7 flex flex-wrap gap-3">
            <a href={paper.href} download className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-primary-700 px-5 text-sm font-bold text-white hover:bg-primary-800 ${buttonFocus}`} aria-label={`Download ${paper.title} PDF`}>
              <Download aria-hidden="true" className="h-4 w-4" />Download PDF
            </a>
            <a href={paper.href} target="_blank" rel="noopener noreferrer" className={`inline-flex min-h-11 items-center justify-center gap-1.5 rounded-xl border border-neutral-200 bg-white px-4 text-sm font-bold text-neutral-700 hover:bg-neutral-50 ${buttonFocus}`} aria-label={`Open ${paper.title} PDF in a new tab`}>
              Open PDF<ArrowUpRight aria-hidden="true" className="h-4 w-4" />
            </a>
          </div>
          <p className="mt-3 flex items-center gap-2 text-xs leading-5 text-neutral-500"><CheckCircle2 aria-hidden="true" className="h-4 w-4 shrink-0 text-primary-700" />Free printable PDF. Answers and marking guidance included. No sign-in needed.</p>

          <section aria-labelledby="inside-paper" className="mt-12">
            <h2 id="inside-paper" className="text-xl font-bold">What's inside this paper</h2>
            <ul className="mt-4 space-y-2.5">
              {detail.inside.map(item => <li key={item} className="flex gap-3 text-sm leading-6 text-neutral-600"><CheckCircle2 aria-hidden="true" className="mt-1 h-4 w-4 shrink-0 text-primary-700" /><span>{item}</span></li>)}
            </ul>
          </section>

          {detail.chapterSample && <section aria-labelledby="chapter-sample" className="mt-12">
            <h2 id="chapter-sample" className="text-xl font-bold">Chapters this paper samples</h2>
            <p className="mt-2 max-w-2xl text-sm leading-6 text-neutral-600">One or more questions from each Class {paper.classLevel} {paper.subject} chapter. This is selective concept sampling, not exhaustive syllabus coverage.</p>
            <ul className="mt-4 grid gap-2 sm:grid-cols-2">
              {detail.chapterSample.map(c => <li key={c.chapter} className="flex items-center justify-between gap-3 rounded-xl border border-neutral-200 bg-white px-4 py-2.5 text-sm"><span className="font-semibold text-dark">{c.chapter}</span><span className="shrink-0 text-xs font-bold text-neutral-500">{c.questions} {c.questions === 1 ? 'question' : 'questions'}</span></li>)}
            </ul>
          </section>}

          {samples && <section aria-labelledby="sample-questions" className="mt-12">
            <h2 id="sample-questions" className="text-xl font-bold">Sample questions with answers from this paper</h2>
            <p className="mt-2 max-w-2xl text-sm leading-7 text-neutral-600">Try these {samples.questions.length} questions from the PDF before reading the answers underneath each one. The full paper has {paper.questions} questions.</p>
            <ol className="mt-6 space-y-6">
              {samples.questions.map(q => <li key={q.number} className="rounded-2xl border border-neutral-200 bg-white p-5">
                <p className="text-xs font-bold uppercase tracking-wide text-neutral-500">Question {q.number} · {q.marks} {q.marks === 1 ? 'mark' : 'marks'}{q.chapter ? ` · ${q.chapter}` : ''}</p>
                <p className="mt-2 text-sm font-semibold leading-7 text-dark">{q.stem}</p>
                {q.options && <ul className="mt-3 space-y-1 text-sm leading-6 text-neutral-600">{q.options.map((o, i) => <li key={o}>{String.fromCharCode(65 + i)}. {o}</li>)}</ul>}
                <p className="mt-4 text-sm leading-7 text-neutral-700"><span className="font-bold text-primary-800">Answer{q.kind === 'objective' ? `: ${q.answer}. ` : ': '}</span>{q.kind === 'objective' ? q.explanation : q.answer}</p>
                {q.marking && <p className="mt-2 text-xs leading-6 text-neutral-500"><span className="font-bold">Marking:</span> {q.marking}</p>}
              </li>)}
            </ol>
          </section>}

          <section aria-labelledby="paper-format" className="mt-12">
            <h2 id="paper-format" className="text-xl font-bold">Format and how to use it</h2>
            <p className="mt-3 max-w-2xl text-sm leading-7 text-neutral-600">{detail.sections.map(s => `${s.name.replace(' · ', ': ')} (${s.questions} questions, ${s.marks} marks)`).join('; ')}. Suggested time: {paper.minutes} minutes{paper.format === 'mixed' ? ', with no internal choice' : ''}. {detail.answersNote}</p>
            {detail.studyGuide && <p className="mt-3 text-sm leading-7 text-neutral-600">Want an explanation first? Read the <Link to={detail.studyGuide.href} className="font-bold text-primary-700 underline underline-offset-4">{detail.studyGuide.label.replace(/^Read the /, '')}</Link>.</p>}
          </section>

          {practicePath && <section aria-labelledby="online-practice" className="mt-10 rounded-2xl border border-primary-100 bg-primary-50 p-6">
            <h2 id="online-practice" className="text-xl font-bold">Try online practice</h2>
            <p className="mt-3 text-sm leading-7 text-neutral-600">{paper.format === 'mixed' ? 'Choose a Class 8 subject and chapter for a separate online session.' : `Open practice setup for ${paper.title}. Check the chapter, choose a mode, then start when you are ready.`} No account needed to start: you can answer straight away and keep the results later. Online questions are separate from this PDF; your PDF answers are not uploaded or graded here.</p>
            <Link to={practicePath} className={`mt-4 inline-flex min-h-12 items-center gap-2 rounded-xl bg-primary-700 px-5 py-3 text-sm font-bold text-white hover:bg-primary-800 ${buttonFocus}`}>
              {paper.format === 'mixed' ? 'Choose online practice' : 'Set up chapter practice'} <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </Link>
          </section>}

          <section aria-labelledby="source-note" className="mt-12 max-w-3xl">
            <h2 id="source-note" className="text-sm font-bold uppercase tracking-wide text-neutral-500">Source and originality</h2>
            <p className="mt-2 text-sm leading-7 text-neutral-600">{detail.sourceNote}{samples && samples.references.length > 0 ? ` ${samples.references.join(' ')}` : ''}</p>
          </section>
        </div>

        <aside className="min-w-0 lg:pt-2">
          <div className={`relative flex h-44 items-center justify-between overflow-hidden rounded-2xl border border-neutral-200 px-6 sm:h-52 ${paper.subject === 'Science' ? 'bg-[#edf5f1]' : 'bg-[#f6eedc]'}`} aria-hidden="true">
            <div className="z-10"><p className="text-[10px] font-bold uppercase tracking-[0.15em] text-neutral-500">Evater · Class {paper.classLevel}</p><p className="mt-3 max-w-40 text-2xl font-bold leading-tight text-[#173b38]">{paper.topic}</p><p className="mt-2 text-xs text-neutral-600">Practice. Check. Improve.</p></div>
            <div className="absolute -right-3 top-6 rotate-12 rounded-xl border border-white bg-white/70 p-6 shadow-sm"><FileText className="h-20 w-16 text-primary-700/50" strokeWidth={1} /></div>
          </div>

          <div className="mt-6 rounded-2xl border border-neutral-200 bg-white p-5">
            <h2 className="text-sm font-bold text-dark">More Class {paper.classLevel} {paper.subject} papers</h2>
            <ul className="mt-3 space-y-2">
              {related.map(({ d, p }) => <li key={d.slug}><Link to={d.path} className="group flex items-center justify-between gap-2 rounded-lg px-2 py-2 text-sm font-semibold text-primary-800 hover:bg-primary-50">
                <span className="min-w-0 truncate">{p.format === 'mixed' ? p.title : p.topic}</span>
                <ArrowUpRight aria-hidden="true" className="h-4 w-4 shrink-0 text-neutral-400 group-hover:text-primary-700" />
              </Link></li>)}
            </ul>
            <Link to={collection.path} className="mt-3 inline-flex min-h-11 items-center gap-1.5 px-2 text-sm font-bold text-primary-700 hover:underline underline-offset-4">Browse all {collection.label} papers</Link>
          </div>

          {detail.studyGuide && <Link to={detail.studyGuide.href} className="mt-6 flex items-center gap-3 rounded-2xl border border-primary-100 bg-primary-50 p-5 hover:bg-primary-100">
            <BookOpen aria-hidden="true" className="h-6 w-6 shrink-0 text-primary-700" />
            <span><span className="block text-sm font-bold text-primary-900">Revise the chapter first</span><span className="mt-0.5 block text-xs leading-5 text-primary-800">{detail.studyGuide.label} with worked explanations and quick checks.</span></span>
          </Link>}

        </aside>
      </div>
    </main>
    {!user && <Footer />}
  </div>
}
