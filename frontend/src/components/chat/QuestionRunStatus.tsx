import { useState } from 'react'
import { RemoveButton, Spinner, StopButton } from '@infra/ui'
import type { QuestionRunState } from '@/hooks/useQuestionRun'
import { useT } from '@/i18n/LanguageContext'

interface Props {
  run: QuestionRunState
  /** Ask the run to stop after the question in flight. */
  onStop: () => Promise<void>
  /** Clear a finished run's notice. */
  onDismiss: () => void
}

/**
 * Where the question list filling this chat stands, above the composer.
 *
 * While it runs: which question it is on, how many could not be answered, and
 * Stop, which lands after the question in flight. Once it ends: how many were
 * answered and which numbers were not, since a question that failed left no
 * turn in the chat to show it.
 */
export function QuestionRunStatus({ run, onStop, onDismiss }: Props) {
  const t = useT()
  const [stopping, setStopping] = useState(false)
  const active = run.phase === 'queued' || run.phase === 'running'
  const total = run.total ?? run.answered + run.failed.length

  let line: string
  if (run.phase === 'queued') {
    line = t('questions.status_queued')
  } else if (run.phase === 'running') {
    line =
      run.total === null
        ? t('questions.status_starting')
        : t('questions.status_running', { current: Math.min(run.done + 1, run.total), total: run.total })
    if (run.failed.length > 0) line += ` · ${t('questions.status_failed_count', { count: run.failed.length })}`
  } else if (run.phase === 'completed') {
    line = t('questions.status_done', { answered: run.answered, total })
  } else if (run.phase === 'cancelled') {
    line =
      run.reason === 'session_gone'
        ? t('questions.status_session_gone')
        : t('questions.status_stopped', { answered: run.answered, total })
  } else {
    line = run.reason === 'questions_aborted' ? t('questions.status_aborted') : t('questions.status_error')
  }
  if (active && stopping) line = t('questions.stopping')
  const notAnswered =
    !active && run.failed.length > 0
      ? t(run.failed.length === 1 ? 'questions.not_answered_one' : 'questions.not_answered_other', {
          list: run.failed.join(', ')
        })
      : null

  const stop = async () => {
    if (!window.confirm(t('questions.stop_confirm'))) return
    setStopping(true)
    try {
      await onStop()
    } catch {
      setStopping(false)
    }
  }

  return (
    <div
      role="status"
      data-testid="question-run-status"
      className="mb-2 flex items-center gap-2 rounded-md border border-border bg-muted px-3 py-2 text-xs"
    >
      {active && (
        <span aria-hidden="true" className="inline-flex">
          <Spinner className="border-border" label={line} />
        </span>
      )}
      <span className="min-w-0 flex-1">
        {line}
        {notAnswered && ` ${notAnswered}`}
      </span>
      {active ? (
        <StopButton label={t('questions.stop')} onClick={() => void stop()} disabled={stopping} />
      ) : (
        <RemoveButton label={t('questions.dismiss')} onClick={onDismiss} />
      )}
    </div>
  )
}
