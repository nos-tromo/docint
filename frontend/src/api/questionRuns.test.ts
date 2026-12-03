import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from './client'
import { startQuestionRun, type QuestionRunRequest } from './questionRuns'

const BODY: QuestionRunRequest = {
  collection: 'docs',
  text: 'Who signed?\nWhen?',
  metadata_filters: [],
  retrieval_target: 'all',
  reasoning: false
}

function answer(status: number, body: unknown) {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue({
      ok: status < 400,
      status,
      json: async () => body,
      text: async () => JSON.stringify(body)
    })
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('startQuestionRun', () => {
  it('posts the file and its settings and names the chat the run fills', async () => {
    answer(202, { job_id: 'job-1', session_id: 'session-1', questions: 2 })

    await expect(startQuestionRun(BODY)).resolves.toEqual({
      job_id: 'job-1',
      session_id: 'session-1',
      questions: 2,
      adopted: false
    })
    const [url, init] = (fetch as unknown as ReturnType<typeof vi.fn>).mock.calls[0]
    expect(String(url)).toContain('/sessions/question-runs')
    expect(JSON.parse(String((init as RequestInit).body))).toEqual(BODY)
  })

  it('adopts the run already in flight in the collection', async () => {
    answer(409, { detail: { message: 'busy', job_id: 'job-0', session_id: 'session-0' } })

    await expect(startQuestionRun(BODY)).resolves.toEqual({
      job_id: 'job-0',
      session_id: 'session-0',
      adopted: true
    })
  })

  it('passes a refusal on with its code', async () => {
    answer(422, { detail: { code: 'too_many', limit: 100, index: null } })

    const error = await startQuestionRun(BODY).catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(422)
  })
})
