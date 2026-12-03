import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { IngestEvent } from '@/api/types'
import { useIngestJobsStore } from '@/stores/ingestJobs'
import { questionRunFor, readQuestionRun, useQuestionRun } from './useQuestionRun'

const frame = (event: IngestEvent['event'], data: Record<string, unknown> = {}): IngestEvent => ({ event, data })

describe('readQuestionRun', () => {
  it('follows a run by its latest progress frame', () => {
    const run = readQuestionRun('j1', [
      frame('questions_started', { target: 's1' }),
      frame('questions_progress', { done: 2, total: 5, answered: 1, failed: [2] })
    ])

    expect(run).toEqual({ jobId: 'j1', phase: 'running', done: 2, total: 5, answered: 1, failed: [2], reason: null })
  })

  it('names how a run ended, and why when it ended early', () => {
    expect(readQuestionRun('j1', [frame('questions_started'), frame('questions_completed')]).phase).toBe('completed')
    const gone = readQuestionRun('j1', [
      frame('questions_started'),
      frame('warning', { code: 'session_gone' }),
      frame('questions_cancelled')
    ])
    expect([gone.phase, gone.reason]).toEqual(['cancelled', 'session_gone'])
    const aborted = readQuestionRun('j1', [
      frame('questions_started'),
      frame('warning', { code: 'questions_aborted', failed: [1, 2, 3] }),
      frame('error', { code: 'questions_failed' })
    ])
    expect([aborted.phase, aborted.reason, aborted.failed]).toEqual(['failed', 'questions_aborted', [1, 2, 3]])
  })

  it('keeps only numbers from a frame’s failed list', () => {
    const run = readQuestionRun('j1', [frame('questions_progress', { failed: [1, 'two', null, 3] })])
    expect(run.failed).toEqual([1, 3])
  })
})

describe('questionRunFor', () => {
  it('finds the newest run whose started frame names the chat', () => {
    const events = {
      old: [frame('questions_started', { target: 's1' }), frame('questions_completed')],
      other: [frame('questions_started', { target: 's2' })],
      ingest: [frame('ingestion_started', { target: 's1' })],
      newer: [frame('questions_started', { target: 's1' })]
    }

    expect(questionRunFor(events, 's1')).toBe('newer')
    expect(questionRunFor(events, 's3')).toBeNull()
    expect(questionRunFor(events, null)).toBeNull()
  })
})

describe('useQuestionRun', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    useIngestJobsStore.getState().clear()
  })

  it('forgets a dismissed run, even one the job list once reported as waiting', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ ok: true, status: 200, json: async () => ({ ok: true }), text: async () => '{"ok":true}' }))
    )
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 30_000 } } })
    // What the job list said before the run's first frame arrived.
    qc.setQueryData(['question-runs', 's1', null], { job_id: 'j1', kind: 'questions', target: 's1', status: 'running' })
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', frame('questions_started', { target: 's1' }))
    store.appendEvent('j1', frame('questions_completed'))
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={qc}>{children}</QueryClientProvider>
    )
    const { result } = renderHook(() => useQuestionRun('s1'), { wrapper })
    expect(result.current.run?.phase).toBe('completed')

    await act(() => result.current.dismiss())

    expect(result.current.run).toBeNull()
  })
})
