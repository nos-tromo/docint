import { useEffect, useMemo } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { cancelIngestJob, dismissIngestJob, listIngestJobs } from '@/api/jobs'
import type { IngestEvent } from '@/api/types'
import { sessionsKey } from '@/hooks/useSessions'
import { useIngestJobsStore } from '@/stores/ingestJobs'
import { useUiStore } from '@/stores/ui'

/** Where a question-list run stands. */
export type QuestionRunPhase = 'queued' | 'running' | 'completed' | 'cancelled' | 'failed'

/** A question-list run as its frames describe it: counts and question numbers, never text. */
export interface QuestionRunState {
  jobId: string
  phase: QuestionRunPhase
  /** Questions finished, answered or failed. */
  done: number
  /** Questions in the run; `null` until its first progress frame. */
  total: number | null
  answered: number
  /** The 1-based numbers of the questions that failed. */
  failed: number[]
  /** Why a run ended early: `session_gone` (its chat was deleted) or `questions_aborted`. */
  reason: string | null
}

const numbers = (value: unknown): number[] =>
  Array.isArray(value) ? value.filter((entry): entry is number => typeof entry === 'number') : []

/**
 * Fold one run's frames into its state.
 *
 * @param jobId - The run's job id.
 * @param frames - Its frames, as the job store holds them.
 * @returns The run's state.
 */
export function readQuestionRun(jobId: string, frames: IngestEvent[]): QuestionRunState {
  const run: QuestionRunState = { jobId, phase: 'running', done: 0, total: null, answered: 0, failed: [], reason: null }
  for (const frame of frames) {
    const data = frame.data ?? {}
    switch (frame.event) {
      case 'questions_progress':
        if (typeof data.done === 'number') run.done = data.done
        if (typeof data.total === 'number') run.total = data.total
        if (typeof data.answered === 'number') run.answered = data.answered
        run.failed = numbers(data.failed)
        break
      case 'warning':
        if (typeof data.code === 'string') run.reason = data.code
        if (Array.isArray(data.failed)) run.failed = numbers(data.failed)
        break
      case 'questions_completed':
        run.phase = 'completed'
        break
      case 'questions_cancelled':
        run.phase = 'cancelled'
        break
      case 'error':
        run.phase = 'failed'
        break
    }
  }
  return run
}

/**
 * The newest question-list run filling a chat, among the job logs.
 *
 * A run's started frame names the chat it fills (`target`); the stream replays
 * jobs oldest first, so the last match is the newest.
 *
 * @param events - Every job's log, by job id.
 * @param sessionId - The chat.
 * @returns The run's job id, or `null`.
 */
export function questionRunFor(events: Record<string, IngestEvent[]>, sessionId: string | null): string | null {
  if (!sessionId) return null
  let found: string | null = null
  for (const [jobId, frames] of Object.entries(events)) {
    if (frames.some((frame) => frame.event === 'questions_started' && frame.data?.target === sessionId)) {
      found = jobId
    }
  }
  return found
}

/** A run still waiting for a slot sends no frames; until it starts, the job list is asked again this often. */
const QUEUED_POLL_MS = 3000

/**
 * The question-list run filling a chat, with its stop and dismiss actions.
 *
 * Frames come from the owner-multiplexed job stream `Shell` keeps open, so a
 * run is followed from any tab and found again after a reload. A run waiting
 * for a slot has sent none yet, so the job list is read for it until it starts.
 * Each question that finishes refreshes the chat's history, which is where its
 * answer is shown.
 *
 * @param sessionId - The chat.
 * @returns The run, `null` when none fills this chat; `stop` asks it to stop
 *   after the question in flight, `dismiss` clears a finished run's notice.
 */
export function useQuestionRun(sessionId: string | null) {
  const qc = useQueryClient()
  const events = useIngestJobsStore((s) => s.events)
  const dropJob = useIngestJobsStore((s) => s.dropJob)
  const owner = useUiStore((s) => s.selectedOwner)
  const streamedId = useMemo(() => questionRunFor(events, sessionId), [events, sessionId])
  const streamed = useMemo(
    () => (streamedId ? readQuestionRun(streamedId, events[streamedId] ?? []) : null),
    [events, streamedId]
  )
  const queuedKey = ['question-runs', sessionId, owner] as const
  const queued = useQuery({
    queryKey: queuedKey,
    queryFn: async () => {
      const { jobs } = await listIngestJobs(owner)
      return (
        jobs.find(
          (job) =>
            job.kind === 'questions' &&
            job.target === sessionId &&
            (job.status === 'queued' || job.status === 'running')
        ) ?? null
      )
    },
    enabled: !!sessionId && streamed === null,
    // Never from cache: a run seen queued earlier may have ended since, and would show as waiting again.
    staleTime: 0,
    refetchInterval: (query) => (query.state.data ? QUEUED_POLL_MS : false)
  })
  const run: QuestionRunState | null =
    streamed ??
    (queued.data
      ? { jobId: queued.data.job_id, phase: 'queued', done: 0, total: null, answered: 0, failed: [], reason: null }
      : null)

  const done = run?.done ?? 0
  const phase = run?.phase ?? null
  useEffect(() => {
    // Each finished question is a stored turn; the history is where it is shown, and the list names the chat.
    if (sessionId && (done > 0 || phase === 'completed' || phase === 'cancelled' || phase === 'failed')) {
      void qc.invalidateQueries({ queryKey: sessionsKey })
    }
  }, [done, phase, sessionId, qc])

  const stop = async () => {
    if (run) await cancelIngestJob(run.jobId, owner)
  }
  const dismiss = async () => {
    if (!run) return
    try {
      await dismissIngestJob(run.jobId, owner)
    } finally {
      // Both records of it go, or the job list's would bring it back as a run still waiting.
      qc.setQueryData(queuedKey, null)
      dropJob(run.jobId)
    }
  }
  return { run, stop, dismiss }
}
