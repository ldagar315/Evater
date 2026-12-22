-- A graded sample paper a day: the paper, its questions, a student's submission
-- and the marks that come back for it.
--
-- The shape follows question_bank: students can read a published paper and its
-- question text, but never the answer key. correct_option_id, model_answer,
-- marking_criteria and explanation are revoked from anon and authenticated and
-- are read only by the backend service role, which is also the only thing that
-- writes marks. A student can always read their own submission and its marks.
--
-- Submissions are open to the authenticated role on purpose: an anonymous
-- session holds that role, so a first-time visitor can write a paper and be
-- marked before making an account, and keeps the same user id when they convert.

create table public.sample_papers (
  id uuid primary key default gen_random_uuid(),
  slug text not null unique,
  title text not null,
  class_level integer not null check (class_level between 6 and 10),
  subject text not null,
  publish_date date not null unique,
  duration_minutes integer not null check (duration_minutes > 0),
  total_marks integer not null check (total_marks > 0),
  status text not null default 'draft' check (status in ('draft', 'published', 'retired')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

comment on table public.sample_papers is
  'One paper per publish_date. A published paper is what the site serves as that day''s paper.';
comment on column public.sample_papers.publish_date is
  'The calendar day this paper is the paper of the day; unique so two papers cannot claim the same day.';

create table public.sample_paper_questions (
  id uuid primary key default gen_random_uuid(),
  paper_id uuid not null references public.sample_papers(id) on delete cascade,
  position integer not null check (position > 0),
  section text not null,
  question_type text not null check (question_type in ('objective', 'short', 'long', 'case')),
  question_text text not null,
  options_json jsonb,
  correct_option_id text,
  marks integer not null check (marks > 0),
  model_answer text,
  marking_criteria jsonb not null default '[]'::jsonb,
  explanation text,
  created_at timestamptz not null default now(),
  unique (paper_id, position),
  constraint sample_paper_questions_objective_shape check (
    question_type <> 'objective'
    or (options_json is not null and correct_option_id is not null)
  ),
  constraint sample_paper_questions_written_shape check (
    question_type = 'objective'
    or (model_answer is not null and jsonb_array_length(marking_criteria) > 0)
  )
);

comment on column public.sample_paper_questions.marking_criteria is
  'Ordered list of what earns marks, written when the paper is authored. Subjective answers are marked against these, one by one, so a mark is never a model''s opinion.';

create table public.sample_paper_submissions (
  id uuid primary key default gen_random_uuid(),
  paper_id uuid not null references public.sample_papers(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  answers jsonb not null default '{}'::jsonb,
  status text not null default 'submitted' check (status in ('submitted', 'grading', 'graded', 'failed')),
  total_marks integer,
  awarded_marks numeric(6, 2),
  submitted_at timestamptz not null default now(),
  graded_at timestamptz,
  unique (paper_id, user_id)
);

comment on column public.sample_paper_submissions.answers is
  'Question id to the student''s answer: the chosen option id for an objective question, their written text for a subjective one.';

create table public.sample_paper_marks (
  id uuid primary key default gen_random_uuid(),
  submission_id uuid not null references public.sample_paper_submissions(id) on delete cascade,
  question_id uuid not null references public.sample_paper_questions(id) on delete cascade,
  awarded numeric(6, 2) not null,
  max_marks integer not null,
  feedback text not null,
  criteria_hit jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now(),
  unique (submission_id, question_id)
);

comment on column public.sample_paper_marks.feedback is
  'What the student sees under the question: what earned marks, what was missing, and the model answer.';

create index sample_paper_questions_paper_idx on public.sample_paper_questions (paper_id, position);
create index sample_paper_submissions_user_idx on public.sample_paper_submissions (user_id, submitted_at desc);
create index sample_paper_submissions_paper_idx on public.sample_paper_submissions (paper_id);
create index sample_paper_marks_submission_idx on public.sample_paper_marks (submission_id);

alter table public.sample_papers enable row level security;
alter table public.sample_paper_questions enable row level security;
alter table public.sample_paper_submissions enable row level security;
alter table public.sample_paper_marks enable row level security;

-- Anyone, signed in or not, can read a published paper and its questions.
create policy sample_papers_read_published
  on public.sample_papers for select
  to anon, authenticated
  using (status = 'published');

create policy sample_paper_questions_read_published
  on public.sample_paper_questions for select
  to anon, authenticated
  using (
    exists (
      select 1 from public.sample_papers p
      where p.id = sample_paper_questions.paper_id
        and p.status = 'published'
    )
  );

-- The answer key never reaches a student's browser. Same rule as question_bank:
-- the backend service role reads these columns and decides the marks.
revoke select (correct_option_id, model_answer, marking_criteria, explanation)
  on public.sample_paper_questions from anon, authenticated;

-- A student owns their submission: they can create it, read it and rewrite the
-- answers while it is still submitted. Marks are written only by the backend.
create policy sample_paper_submissions_own_read
  on public.sample_paper_submissions for select
  to authenticated
  using (user_id = auth.uid());

create policy sample_paper_submissions_own_insert
  on public.sample_paper_submissions for insert
  to authenticated
  with check (user_id = auth.uid());

create policy sample_paper_submissions_own_update
  on public.sample_paper_submissions for update
  to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());

-- Marks belong to the submission they were awarded on.
create policy sample_paper_marks_own_read
  on public.sample_paper_marks for select
  to authenticated
  using (
    exists (
      select 1 from public.sample_paper_submissions s
      where s.id = sample_paper_marks.submission_id
        and s.user_id = auth.uid()
    )
  );

grant select on public.sample_papers to anon, authenticated;
grant select on public.sample_paper_questions to anon, authenticated;
grant select, insert, update on public.sample_paper_submissions to authenticated;
grant select on public.sample_paper_marks to authenticated;

grant all on public.sample_papers to service_role;
grant all on public.sample_paper_questions to service_role;
grant all on public.sample_paper_submissions to service_role;
grant all on public.sample_paper_marks to service_role;
