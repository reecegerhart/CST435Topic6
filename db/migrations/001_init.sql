-- 001_init.sql  --  FineTuneFleet data layer (Cloud #3: Supabase)
-- Apply once: Supabase dashboard -> SQL Editor -> New query -> paste -> Run.
--
-- Three tables:
--   documents    the labelled corpus, one row per example, with a split label
--   experiments  one row per run: the zero-shot baseline + every fine-tune config
--   predictions  one row per served prediction, joined to the experiment that served it
--
-- Privacy invariant: customer text sent to /predict is NEVER stored. predictions
-- keeps only a (salted) SHA-256 hash, the length, and the model output.

-- ---------------------------------------------------------------------------
-- documents: the public benchmark corpus used for training/evaluation.
-- text_sha256 is UNIQUE, so the same (normalised) text cannot appear in two
-- splits -- the database itself enforces "no train/test leakage".
-- ---------------------------------------------------------------------------
create table if not exists documents (
    id             bigint generated always as identity primary key,
    source_dataset text        not null,
    source_index   integer,
    text           text        not null,
    label          integer     not null,
    label_name     text        not null,
    split          text        not null check (split in ('train', 'val', 'test')),
    char_len       integer     not null,
    text_sha256    text        not null unique,
    created_at     timestamptz not null default now()
);
create index if not exists idx_documents_split on documents (split);

-- ---------------------------------------------------------------------------
-- experiments: leaderboard source. kind = 'zero_shot' (baseline row) or
-- 'fine_tune'. Every metric carries a 95% bootstrap CI (low/high columns).
-- Anon-readable (read-only) so the Streamlit tier can query it directly.
-- ---------------------------------------------------------------------------
create table if not exists experiments (
    id            bigint generated always as identity primary key,
    name          text        not null,
    kind          text        not null check (kind in ('zero_shot', 'fine_tune')),
    base_model    text        not null,
    dataset_name  text        not null,
    seed          integer,
    hyperparams   jsonb       not null default '{}'::jsonb,
    n_train       integer,
    n_val         integer,
    n_test        integer,

    val_macro_f1          double precision,
    val_macro_f1_ci_low   double precision,
    val_macro_f1_ci_high  double precision,
    val_accuracy          double precision,
    val_accuracy_ci_low   double precision,
    val_accuracy_ci_high  double precision,

    test_macro_f1          double precision,
    test_macro_f1_ci_low   double precision,
    test_macro_f1_ci_high  double precision,
    test_accuracy          double precision,
    test_accuracy_ci_low   double precision,
    test_accuracy_ci_high  double precision,

    -- paired-bootstrap improvement of this run over the zero-shot baseline (test macro-F1)
    delta_f1          double precision,
    delta_f1_ci_low   double precision,
    delta_f1_ci_high  double precision,

    train_seconds    double precision,
    eval_latency_ms  double precision,   -- mean per-example CPU latency at eval time
    n_params         bigint,
    trainer_log      jsonb,              -- Hugging Face Trainer log_history
    is_deployed      boolean     not null default false,
    checkpoint_path  text,               -- object path in the Storage bucket 'checkpoints'
    git_sha          text,
    created_at       timestamptz not null default now()
);
-- at most one deployed experiment at any time
create unique index if not exists one_deployed_experiment
    on experiments (is_deployed) where is_deployed;

-- ---------------------------------------------------------------------------
-- predictions: one row per served prediction. experiment_id says WHICH run
-- served it (fine-tuned deployed row, or the zero-shot baseline row).
-- ---------------------------------------------------------------------------
create table if not exists predictions (
    id               bigint generated always as identity primary key,
    experiment_id    bigint      not null references experiments (id) on delete cascade,
    model_kind       text        not null check (model_kind in ('fine_tuned', 'zero_shot')),
    source           text        not null default 'api'
                                 check (source in ('api', 'try_it', 'benchmark')),
    text_sha256      text        not null,
    text_len         integer     not null,
    predicted_label  integer     not null,
    class_name       text        not null,
    confidence       double precision not null,
    needs_review     boolean     not null default false,
    latency_ms       double precision not null,
    created_at       timestamptz not null default now()
);
create index if not exists idx_predictions_experiment on predictions (experiment_id);
create index if not exists idx_predictions_created    on predictions (created_at desc);

-- ---------------------------------------------------------------------------
-- Row Level Security. Only `experiments` is readable with the anon key.
-- documents and predictions have NO anon policy => anon cannot read or write
-- them. The API uses the service-role key, which bypasses RLS.
-- ---------------------------------------------------------------------------
alter table documents   enable row level security;
alter table experiments enable row level security;
alter table predictions enable row level security;

drop policy if exists "anon can read experiments" on experiments;
create policy "anon can read experiments"
    on experiments for select
    to anon
    using (true);

-- ---------------------------------------------------------------------------
-- Storage bucket for the deployed checkpoint (private; service-role only).
-- ---------------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('checkpoints', 'checkpoints', false)
on conflict (id) do nothing;
