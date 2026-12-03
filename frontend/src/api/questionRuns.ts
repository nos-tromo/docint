import { apiPost, ApiError } from './client'
import type { MetadataFilter, RetrievalTarget } from './types'

/** What a question-list run is started with: the file's text and the settings every question shares. */
export interface QuestionRunRequest {
  collection: string
  text: string
  metadata_filters: MetadataFilter[]
  retrieval_target: RetrievalTarget
  reasoning: boolean
}

/** A run queued, or the one already in flight in this collection. */
export interface QuestionRunStarted {
  job_id: string
  session_id: string
  /** How many questions the server found; absent when an in-flight run was adopted. */
  questions?: number
  /** Whether this is the run already in flight rather than the one just sent. */
  adopted: boolean
}

/**
 * Queue a question-list run. The server creates the chat it fills and names it here.
 *
 * A 409 means a list is already running in this collection: its job and chat are
 * adopted, so the caller opens that chat rather than failing.
 *
 * @param body - The file's text and the run's settings.
 * @returns The job and its chat.
 */
export async function startQuestionRun(body: QuestionRunRequest): Promise<QuestionRunStarted> {
  try {
    const res = await apiPost<{ job_id: string; session_id: string; questions: number }>(
      '/sessions/question-runs',
      body
    )
    return { ...res, adopted: false }
  } catch (e) {
    if (e instanceof ApiError && e.status === 409) {
      const detail = (e.detail as { detail?: { job_id?: unknown; session_id?: unknown } } | null)?.detail
      if (typeof detail?.job_id === 'string' && typeof detail.session_id === 'string') {
        return { job_id: detail.job_id, session_id: detail.session_id, adopted: true }
      }
    }
    throw e
  }
}
