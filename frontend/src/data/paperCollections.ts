export type PaperCollectionKey = 'all' | 'maths' | 'science'
interface PaperCollection { path: string; label: string; title: string; description: string; heading: string; intro: string; coverage: string; shelf: string; listHeading: string; subject?: 'Mathematics' | 'Science' }
export const paperCollections: Record<PaperCollectionKey, PaperCollection> = {
  all: {
    path: '/papers/', label: 'All Class 8 papers', title: 'CBSE Class 8 Sample Papers: Maths & Science with Answers (PDF) | Evater',
    description: 'Download 29 original Class 8 Maths and Science papers on the CBSE syllabus: 27 chapter papers and 2 longer mixed-chapter papers. Printable PDFs with answers, solutions and marking guidance. No sign-in needed.',
    heading: 'Class 8 sample papers',
    intro: 'Choose a quick chapter revision paper or a longer mixed-chapter Maths or Science paper. Print the PDF and check your answers after you finish.',
    coverage: 'Browse 14 Mathematics and 13 Science chapter papers, covering topics from Ganita Prakash and Curiosity. Find a paper by chapter name or by a topic such as percentages, forces or light.',
    shelf: '27 chapter papers + 2 mixed-chapter papers.', listHeading: 'Browse all 29 practice papers',
  },
  maths: {
    path: '/papers/class-8-maths/', label: 'Class 8 Maths', title: 'CBSE Class 8 Maths Sample Papers with Solutions (PDF) | Evater',
    description: 'Practise Class 8 Maths with 14 chapter papers and a longer 60-mark mixed-chapter paper. Download PDFs with answers, worked solutions and marking guidance, from squares and cubes to area.',
    heading: 'Class 8 Maths sample papers',
    intro: 'Choose a 45-minute chapter paper or a 150-minute mixed-chapter paper. Show your working, then compare it with the model answers.',
    coverage: 'These 14 papers cover topics from Ganita Prakash: squares and cubes, powers, number systems, quadrilaterals, divisibility, algebraic identities, ratios, percentages, the Pythagoras theorem, geometric themes, data and graphs, algebra puzzles and area.',
    shelf: '14 Maths chapter papers + 1 mixed-chapter paper.', listHeading: 'Browse 15 Maths practice papers', subject: 'Mathematics',
  },
  science: {
    path: '/papers/class-8-science/', label: 'Class 8 Science', title: 'CBSE Class 8 Science Sample Papers with Solutions (PDF) | Evater',
    description: 'Download 13 Class 8 Science chapter papers and a longer 60-mark mixed-chapter paper with answers and solutions. Printable Curiosity-topic practice PDFs for investigation, forces, matter, light and more.',
    heading: 'Class 8 Science sample papers',
    intro: 'Check what you understand, not just what you remember. Choose chapter revision or longer mixed-chapter practice, and attempt the objective and written-response questions before reading the answers.',
    coverage: 'These 13 papers cover topics from Curiosity: scientific investigation, microorganisms, health, electricity, forces, pressure and winds, particles, elements and mixtures, solutions, light, skies and calendars, ecosystems, and Earth as a life-sustaining planet.',
    shelf: '13 Science chapter papers + 1 mixed-chapter paper.', listHeading: 'Browse 14 Science practice papers', subject: 'Science',
  },
}
