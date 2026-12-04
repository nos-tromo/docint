import { afterEach, describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QuestionRunStatus } from './QuestionRunStatus'
import type { QuestionRunState } from '@/hooks/useQuestionRun'

const RUN: QuestionRunState = { jobId: 'j1', phase: 'running', done: 2, total: 5, answered: 1, failed: [2], reason: null }

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('QuestionRunStatus', () => {
  it('says which question a run is on and how many went unanswered', () => {
    render(<QuestionRunStatus run={RUN} onStop={vi.fn()} onDismiss={vi.fn()} />)

    expect(screen.getByTestId('question-run-status')).toHaveTextContent('Question 3 of 5 · 1 not answered')
    expect(screen.getByRole('button', { name: 'Stop question list' })).toBeInTheDocument()
  })

  it('stops only once the user confirms, and says it stops after the question in flight', async () => {
    const onStop = vi.fn().mockResolvedValue(undefined)
    const confirm = vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true)
    vi.stubGlobal('confirm', confirm)
    render(<QuestionRunStatus run={RUN} onStop={onStop} onDismiss={vi.fn()} />)

    await userEvent.click(screen.getByRole('button', { name: 'Stop question list' }))
    expect(onStop).not.toHaveBeenCalled()
    await userEvent.click(screen.getByRole('button', { name: 'Stop question list' }))

    expect(onStop).toHaveBeenCalledOnce()
    expect(screen.getByTestId('question-run-status')).toHaveTextContent('Stopping after the current question')
  })

  it('names the numbers a finished run could not answer, and can be dismissed', async () => {
    const onDismiss = vi.fn()
    render(
      <QuestionRunStatus
        run={{ ...RUN, phase: 'completed', done: 5, answered: 3, failed: [2, 4] }}
        onStop={vi.fn()}
        onDismiss={onDismiss}
      />
    )

    expect(screen.getByTestId('question-run-status')).toHaveTextContent(
      '3 of 5 questions answered. Questions 2, 4 were not answered.'
    )
    await userEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(onDismiss).toHaveBeenCalledOnce()
  })

  it.each([
    [{ phase: 'cancelled', reason: 'session_gone' }, 'The chat was deleted, so the question list stopped.'],
    [{ phase: 'cancelled', reason: null }, 'Stopped after 1 of 5 questions.'],
    [{ phase: 'failed', reason: 'questions_aborted' }, 'several questions in a row could not be answered'],
    [{ phase: 'queued', total: null }, 'waiting for a free slot']
  ] as const)('explains a run that is %o', (state, text) => {
    render(<QuestionRunStatus run={{ ...RUN, ...state }} onStop={vi.fn()} onDismiss={vi.fn()} />)

    expect(screen.getByTestId('question-run-status')).toHaveTextContent(text)
  })
})
