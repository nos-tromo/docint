import { describe, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QuestionListCard } from './QuestionListCard'

const props = {
  name: 'weekly.txt',
  collection: 'docs',
  target: 'documents' as const,
  filterCount: 2,
  reasoning: true,
  error: null,
  busy: false
}

describe('QuestionListCard', () => {
  it('shows the count, the first questions and the settings every question is asked under', () => {
    render(
      <QuestionListCard
        {...props}
        questions={['Who signed?', 'When?', 'Where?', 'Why?', 'How?']}
        onStart={vi.fn()}
        onDiscard={vi.fn()}
      />
    )
    const card = screen.getByTestId('question-list-card')

    expect(card).toHaveTextContent('Question list: weekly.txt · 5 questions')
    expect(within(card).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Who signed?',
      'When?',
      'Where?'
    ])
    expect(card).toHaveTextContent('and 2 more')
    expect(card).toHaveTextContent('Documents')
    expect(card).toHaveTextContent('2 rules')
    expect(card).toHaveTextContent('Each question is answered on its own')
  })

  it('starts and discards on its two buttons', async () => {
    const onStart = vi.fn()
    const onDiscard = vi.fn()
    render(<QuestionListCard {...props} questions={['Who signed?']} onStart={onStart} onDiscard={onDiscard} />)

    await userEvent.click(screen.getByRole('button', { name: 'Run questions' }))
    await userEvent.click(screen.getByRole('button', { name: 'Discard' }))

    expect(onStart).toHaveBeenCalledOnce()
    expect(onDiscard).toHaveBeenCalledOnce()
  })

  it('offers no start for a file that cannot run, and says why', () => {
    render(
      <QuestionListCard
        {...props}
        questions={null}
        error="The file holds no questions."
        onStart={vi.fn()}
        onDiscard={vi.fn()}
      />
    )

    expect(screen.getByRole('alert')).toHaveTextContent('The file holds no questions.')
    expect(screen.queryByRole('button', { name: 'Run questions' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Discard' })).toBeInTheDocument()
  })
})
