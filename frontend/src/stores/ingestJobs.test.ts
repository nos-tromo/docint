import { beforeEach, describe, expect, it } from 'vitest'
import { useIngestJobsStore, selectHasRunningJob } from './ingestJobs'
import type { IngestEvent } from '@/api/types'

const ev = (message: string): IngestEvent => ({
  event: 'ingestion_progress',
  data: { message },
  receivedAt: 0
})

beforeEach(() => useIngestJobsStore.getState().clear())

describe('useIngestJobsStore', () => {
  it('collapses consecutive same-kind progress events', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', ev('Extracting entities: 1/9 chunks processed'))
    appendEvent('job-1', ev('Extracting entities: 2/9 chunks processed'))
    appendEvent('job-1', ev('Extracting entities: 3/9 chunks processed'))

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events).toHaveLength(1)
    expect((events[0].data as { message: string }).message).toContain('3/9')
  })

  it('keeps distinct progress kinds as separate entries', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', ev('Extracting entities: 1/9 chunks processed'))
    appendEvent('job-1', ev('Detecting hate speech: 1/9 chunks processed'))

    expect(useIngestJobsStore.getState().events['job-1']).toHaveLength(2)
  })

  it('collapses interleaved entities and hate frames to one entry each', () => {
    // The backend enriches both stages from one pool, so their counter frames
    // arrive interleaved rather than as two adjacent runs.
    const { appendEvent } = useIngestJobsStore.getState()
    for (let i = 1; i <= 9; i += 1) {
      appendEvent('job-1', ev(`Extracting entities: ${i}/9 chunks processed`))
      appendEvent('job-1', ev(`Detecting hate speech: ${i}/9 chunks processed`))
    }

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events).toHaveLength(2)
    expect((events[0].data as { message: string }).message).toBe(
      'Extracting entities: 9/9 chunks processed'
    )
    expect((events[1].data as { message: string }).message).toBe(
      'Detecting hate speech: 9/9 chunks processed'
    )
  })

  it('collapses every counted stage, not only the two enrichment ones', () => {
    // A run reports reading, transcription, linking and embedding beside
    // entities and hate speech. Collapsing scoped to the enrichment pair
    // appended one entry per tick for all the others — and every append
    // re-scans the whole log.
    const { appendEvent } = useIngestJobsStore.getState()
    for (let i = 1; i <= 20; i += 1) {
      appendEvent('job-1', ev(`Reading files: ${i}/20 files read`))
      appendEvent('job-1', ev(`Transcribing media: ${i}/20 clips processed`))
      appendEvent('job-1', ev(`Extracting entities: ${i}/20 chunks processed`))
    }

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events).toHaveLength(3)
    expect(events.map((e) => (e.data as { message: string }).message)).toEqual([
      'Reading files: 20/20 files read',
      'Transcribing media: 20/20 clips processed',
      'Extracting entities: 20/20 chunks processed'
    ])
  })

  it('does not merge per-file frames whose names differ only in digits', () => {
    // Digit masking gives "indexed 12 chunks: report_v1.pdf" and
    // "indexed 30 chunks: report_v2.pdf" the same kind, but they are distinct
    // files: only the enrichment counters may collapse across the trailing
    // run — everything else keeps adjacent-only collapsing.
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', ev('Core pipeline indexed 12 chunks: report_v1.pdf'))
    appendEvent('job-1', ev('Core pipeline processing PDF (2/2): report_v2.pdf'))
    appendEvent('job-1', ev('Core pipeline indexed 30 chunks: report_v2.pdf'))

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events).toHaveLength(3)
    expect((events[0].data as { message: string }).message).toContain('report_v1.pdf')
  })

  it('does not collapse progress frames across a non-progress entry', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', ev('Extracting entities: 1/9 chunks processed'))
    appendEvent('job-1', { event: 'warning', data: { message: 'heads up' }, receivedAt: 0 })
    appendEvent('job-1', ev('Extracting entities: 2/9 chunks processed'))

    expect(useIngestJobsStore.getState().events['job-1']).toHaveLength(3)
  })

  it('resets a job log on ingestion_started so replays do not duplicate', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    const started: IngestEvent = {
      event: 'ingestion_started',
      data: { collection: 'mydocs' },
      receivedAt: 0
    }
    const warn: IngestEvent = { event: 'warning', data: { message: 'heads up' }, receivedAt: 0 }

    appendEvent('job-1', started)
    appendEvent('job-1', warn)
    // A reconnect replays the same history from the top.
    appendEvent('job-1', started)
    appendEvent('job-1', warn)

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events.map((e) => e.event)).toEqual(['ingestion_started', 'warning'])
  })

  it('collapses repeated summary_progress frames into one entry', () => {
    // progressKind() only recognised `ingestion_progress`, so every per-unit
    // frame of a summary build was appended: a 3,000-unit collection meant
    // 3,000 entries, an O(n) selectHasRunningJob scan per append (~4.5M
    // iterations) and a sidebar re-render per frame.
    const { appendEvent } = useIngestJobsStore.getState()
    for (let i = 1; i <= 50; i += 1) {
      appendEvent('job-1', {
        event: 'summary_progress',
        data: { job_id: 'job-1', message: `Summarizing ${i}/3000`, mapped: i, total_units: 3000 },
        receivedAt: i
      })
    }

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events).toHaveLength(1)
    expect((events[0].data as { mapped: number }).mapped).toBe(50)
  })

  it('resets a job log on summary_started so replays do not duplicate', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    const started: IngestEvent = {
      event: 'summary_started',
      data: { job_id: 'job-1', total_units: 4 },
      receivedAt: 0
    }
    const warn: IngestEvent = { event: 'warning', data: { message: 'heads up' }, receivedAt: 0 }

    appendEvent('job-1', started)
    appendEvent('job-1', warn)
    // A mid-build SSE reconnect replays the same history from the top.
    appendEvent('job-1', started)
    appendEvent('job-1', warn)

    const events = useIngestJobsStore.getState().events['job-1']
    expect(events.map((e) => e.event)).toEqual(['summary_started', 'warning'])
  })

  it('keeps jobs isolated from each other', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', ev('one'))
    appendEvent('job-2', ev('two'))

    expect(useIngestJobsStore.getState().events['job-1']).toHaveLength(1)
    expect(useIngestJobsStore.getState().events['job-2']).toHaveLength(1)
  })

  it('drops a single job without touching the others', () => {
    const { appendEvent, dropJob } = useIngestJobsStore.getState()
    appendEvent('job-1', ev('one'))
    appendEvent('job-2', ev('two'))
    dropJob('job-1')

    expect(useIngestJobsStore.getState().events['job-1']).toBeUndefined()
    expect(useIngestJobsStore.getState().events['job-2']).toHaveLength(1)
  })

  it('treats a summary job as terminated by summary_completed, not stuck running', () => {
    // The owner-multiplexed stream carries summary-job frames through this
    // same store (no kind filter in useIngestJobStream.ts). Its terminal
    // event is summary_completed, not ingestion_complete — before this fix,
    // selectHasRunningJob only recognized the latter, so a finished summary
    // job would report as running forever and leave the sidebar badge stuck
    // on.
    const { appendEvent } = useIngestJobsStore.getState()
    const started: IngestEvent = {
      event: 'summary_started',
      data: { job_id: 'job-1', collection: 'mydocs' },
      receivedAt: 0
    }

    appendEvent('job-1', started)
    // Only the started frame so far — must still count as running so the
    // fix isn't a blanket "always false".
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(true)

    appendEvent('job-1', {
      event: 'summary_completed',
      data: { job_id: 'job-1' },
      receivedAt: 1
    })
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)
  })
})

describe('extract jobs share the store', () => {
  beforeEach(() => useIngestJobsStore.getState().clear())

  it('treats extract_started as the start of a fresh fold', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'extract_started', data: {} } as IngestEvent)
    store.appendEvent('j1', { event: 'warning', data: { message: 'a warning' } } as IngestEvent)
    store.appendEvent('j1', { event: 'extract_started', data: {} } as IngestEvent)
    expect(useIngestJobsStore.getState().events.j1).toHaveLength(1)
  })

  it('stops counting an extract job as running once it completes', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'extract_started', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(true)
    store.appendEvent('j1', { event: 'extract_completed', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)
  })
})

describe('report-PDF jobs share the store', () => {
  beforeEach(() => useIngestJobsStore.getState().clear())

  it('treats report_pdf_started as the start of a fresh fold', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'report_pdf_started', data: {} } as IngestEvent)
    store.appendEvent('j1', { event: 'warning', data: { message: 'a warning' } } as IngestEvent)
    // A reconnect replays the job's history from its started frame.
    store.appendEvent('j1', { event: 'report_pdf_started', data: {} } as IngestEvent)
    expect(useIngestJobsStore.getState().events.j1).toHaveLength(1)
  })

  it.each(['report_pdf_completed', 'report_pdf_cancelled'] as const)(
    'marks the job terminal on %s',
    (terminal) => {
      const store = useIngestJobsStore.getState()
      store.appendEvent('j1', { event: 'report_pdf_started', data: {} } as IngestEvent)
      expect(useIngestJobsStore.getState().terminal.j1).toBeUndefined()
      store.appendEvent('j1', { event: terminal, data: {} } as IngestEvent)
      expect(useIngestJobsStore.getState().terminal.j1).toBe(true)
    }
  )

  it('never lights the ingestion badge for a running report PDF', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'report_pdf_started', data: {} } as IngestEvent)
    store.appendEvent('j1', {
      event: 'report_pdf_progress',
      data: { message: 'Laying out page 3', stage: 'layout', page: 3 }
    } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)

    // An ingest job beside it still counts.
    store.appendEvent('j2', { event: 'ingestion_started', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(true)
  })
})

describe('topics jobs share the store', () => {
  beforeEach(() => useIngestJobsStore.getState().clear())

  it('treats topics_started as the start of a fresh fold', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'topics_started', data: {} } as IngestEvent)
    store.appendEvent('j1', { event: 'warning', data: { message: 'a warning' } } as IngestEvent)
    // A reconnect replays the job's history from its started frame.
    store.appendEvent('j1', { event: 'topics_started', data: {} } as IngestEvent)
    expect(useIngestJobsStore.getState().events.j1).toHaveLength(1)
  })

  it('a topics job lights the badge until it completes', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'topics_started', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(true)
    store.appendEvent('j1', { event: 'topics_completed', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)
  })

  it('a topics job lights the badge until it is cancelled', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'topics_started', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(true)
    store.appendEvent('j1', { event: 'topics_cancelled', data: {} } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)
  })

  it('stops lighting the badge when a topics job fails with the plain error frame', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'topics_started', data: {} } as IngestEvent)
    store.appendEvent('j1', { event: 'error', data: { code: 'topics_failed' } } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)
  })

  it.each(['topics_completed', 'topics_cancelled'] as const)('marks the job terminal on %s', (terminal) => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'topics_started', data: {} } as IngestEvent)
    expect(useIngestJobsStore.getState().terminal.j1).toBeUndefined()
    store.appendEvent('j1', { event: terminal, data: {} } as IngestEvent)
    expect(useIngestJobsStore.getState().terminal.j1).toBe(true)
  })
})

describe('live job latch', () => {
  const frame = (event: IngestEvent['event'], receivedAt?: number): IngestEvent => ({ event, data: {}, receivedAt })

  it('latches a job once a frame arrives a second or more after its started frame', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started', 1000))
    appendEvent('j1', frame('topics_progress', 1999))
    expect(useIngestJobsStore.getState().liveJobs.j1).toBeUndefined()

    appendEvent('j1', frame('topics_progress', 2000))
    expect(useIngestJobsStore.getState().liveJobs.j1).toBe(true)
  })

  it('never latches a replay, whose history arrives in one burst', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started', 5000))
    appendEvent('j1', frame('warning', 5000))
    appendEvent('j1', frame('topics_completed', 5000))
    expect(useIngestJobsStore.getState().liveJobs.j1).toBeUndefined()
  })

  it('keeps the latch through a later replay that resets the log', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started', 0))
    appendEvent('j1', frame('topics_completed', 1500))
    expect(useIngestJobsStore.getState().liveJobs.j1).toBe(true)

    appendEvent('j1', frame('topics_started', 9000))
    appendEvent('j1', frame('topics_completed', 9000))
    expect(useIngestJobsStore.getState().liveJobs.j1).toBe(true)
  })

  it('does not count a replayed started frame as a late frame', () => {
    // A second replay restamps the started frame; it says nothing about watching the run.
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started', 0))
    appendEvent('j1', frame('topics_completed', 0))
    appendEvent('j1', frame('topics_started', 9000))
    expect(useIngestJobsStore.getState().liveJobs.j1).toBeUndefined()
  })

  it('needs both arrival stamps', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started'))
    appendEvent('j1', frame('topics_completed', 5000))
    appendEvent('j2', frame('topics_started', 0))
    appendEvent('j2', frame('topics_completed'))
    expect(useIngestJobsStore.getState().liveJobs).toEqual({})
  })

  it('keeps a stable reference while nothing latches', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started', 0))
    const before = useIngestJobsStore.getState().liveJobs
    appendEvent('j1', frame('topics_progress', 10))
    appendEvent('j1', frame('topics_progress', 20))
    expect(useIngestJobsStore.getState().liveJobs).toBe(before)
  })

  it('is dropped with the logs when the stream reopens, and with a dropped job', () => {
    const { appendEvent, dropJob, resetLogs } = useIngestJobsStore.getState()
    appendEvent('j1', frame('topics_started', 0))
    appendEvent('j1', frame('topics_progress', 1000))
    appendEvent('j2', frame('topics_started', 0))
    appendEvent('j2', frame('topics_progress', 1000))
    dropJob('j1')
    expect(useIngestJobsStore.getState().liveJobs).toEqual({ j2: true })

    resetLogs()
    expect(useIngestJobsStore.getState().liveJobs).toEqual({})
  })
})

describe('terminal job tracking', () => {
  it('marks a job terminal on its completion frame and clears it on a replay', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', { event: 'ingestion_started', data: {}, receivedAt: 1 })
    expect(useIngestJobsStore.getState().terminal['job-1']).toBeUndefined()

    appendEvent('job-1', { event: 'ingestion_complete', data: {}, receivedAt: 2 })
    expect(useIngestJobsStore.getState().terminal['job-1']).toBe(true)

    // A reconnect replays the job's history from its started frame; the fold
    // restarts, so the flag must too or it would describe the previous fold.
    appendEvent('job-1', { event: 'ingestion_started', data: {}, receivedAt: 3 })
    expect(useIngestJobsStore.getState().terminal['job-1']).toBeUndefined()
  })

  it('marks a failed job terminal', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', { event: 'error', data: { code: 'ingestion_failed' }, receivedAt: 1 })
    expect(useIngestJobsStore.getState().terminal['job-1']).toBe(true)
  })

  it('keeps a stable reference while only progress frames arrive', () => {
    const { appendEvent } = useIngestJobsStore.getState()
    appendEvent('job-1', { event: 'ingestion_started', data: {}, receivedAt: 1 })
    const before = useIngestJobsStore.getState().terminal
    appendEvent('job-1', { event: 'ingestion_progress', data: { message: 'a 1/9' }, receivedAt: 2 })
    appendEvent('job-1', { event: 'ingestion_progress', data: { message: 'a 2/9' }, receivedAt: 3 })
    // A new identity here re-renders every job card on every progress frame.
    expect(useIngestJobsStore.getState().terminal).toBe(before)
  })

  it('forgets a dropped job', () => {
    const { appendEvent, dropJob } = useIngestJobsStore.getState()
    appendEvent('job-1', { event: 'ingestion_complete', data: {}, receivedAt: 1 })
    dropJob('job-1')
    expect(useIngestJobsStore.getState().terminal['job-1']).toBeUndefined()
  })
})

describe('question-list runs share the store', () => {
  beforeEach(() => useIngestJobsStore.getState().clear())

  it('treats questions_started as the start of a fresh fold', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'questions_started', data: { target: 's1' } } as IngestEvent)
    store.appendEvent('j1', { event: 'warning', data: { code: 'questions_aborted' } } as IngestEvent)
    // A reconnect replays the job's history from its started frame.
    store.appendEvent('j1', { event: 'questions_started', data: { target: 's1' } } as IngestEvent)
    expect(useIngestJobsStore.getState().events.j1).toHaveLength(1)
  })

  it.each(['questions_completed', 'questions_cancelled'] as const)('marks the job terminal on %s', (terminal) => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'questions_started', data: {} } as IngestEvent)
    store.appendEvent('j1', { event: terminal, data: {} } as IngestEvent)
    expect(useIngestJobsStore.getState().terminal.j1).toBe(true)
  })

  it('never lights the ingest badge: a question list ingests nothing', () => {
    const store = useIngestJobsStore.getState()
    store.appendEvent('j1', { event: 'questions_started', data: {} } as IngestEvent)
    store.appendEvent('j1', { event: 'questions_progress', data: { done: 1, total: 3 } } as IngestEvent)
    expect(selectHasRunningJob(useIngestJobsStore.getState())).toBe(false)
  })
})
