import { useId } from 'react'
import { Button } from '@infra/ui'
import type { RetrievalTarget } from '@/api/types'
import type { QuestionListRefusal } from '@/lib/questionList'
import { useT } from '@/i18n/LanguageContext'

/** Questions the card lists before it says how many more there are. */
const PREVIEW = 3

/**
 * Say why a question list cannot run, in the words the server's refusal codes map to.
 *
 * @param t - The translator.
 * @param refusal - The refusal, from reading the file or from the server.
 * @returns The message.
 */
export function questionListRefusalText(
  t: ReturnType<typeof useT>,
  refusal: QuestionListRefusal
): string {
  switch (refusal.code) {
    case 'empty':
      return t('questions.refused_empty')
    case 'too_many':
      return t('questions.refused_too_many', { limit: refusal.limit })
    case 'too_long':
      return t('questions.refused_too_long', { limit: refusal.limit, index: refusal.index })
    case 'encoding':
      return t('questions.refused_encoding')
    case 'too_large':
      return t('questions.refused_too_large')
  }
}

/**
 * Whether a server answer's detail is a question-list refusal.
 *
 * @param detail - The 422 body's `detail`.
 * @returns Whether it names a refusal code this client knows.
 */
export function isQuestionListRefusal(detail: unknown): detail is QuestionListRefusal {
  const code = (detail as { code?: unknown } | null)?.code
  return code === 'empty' || code === 'too_many' || code === 'too_long'
}

interface Props {
  /** The picked file's name. */
  name: string
  /** Its questions, or `null` when it cannot run. */
  questions: string[] | null
  collection: string | null
  target: RetrievalTarget
  filterCount: number
  reasoning: boolean
  /** Why the list cannot run, or why starting it failed. */
  error: string | null
  busy: boolean
  onStart: () => void
  onDiscard: () => void
}

/**
 * A picked question list, before it runs: how many questions, the first few,
 * and the settings every question will be asked under, frozen when it starts.
 *
 * Shown above the composer rather than in a dialog, so a refusal can be read
 * where the file was picked and the settings it names can still be changed in
 * the header before starting.
 */
export function QuestionListCard({
  name,
  questions,
  collection,
  target,
  filterCount,
  reasoning,
  error,
  busy,
  onStart,
  onDiscard
}: Props) {
  const t = useT()
  const titleId = useId()
  const count = questions?.length ?? 0
  return (
    <section
      aria-labelledby={titleId}
      data-testid="question-list-card"
      className="mb-3 space-y-2 rounded-md border border-border bg-background px-3 py-3 text-sm"
    >
      <div id={titleId} className="break-words font-medium">
        {t('questions.card_title', { name })}
        {questions && (
          <span className="font-normal text-muted-foreground">
            {' · '}
            {t(count === 1 ? 'questions.count_one' : 'questions.count_other', { count })}
          </span>
        )}
      </div>
      {questions && (
        <>
          {/* Inside: each row truncates, and its overflow would clip a marker hung outside. */}
          <ol className="list-inside list-decimal space-y-0.5 text-muted-foreground">
            {questions.slice(0, PREVIEW).map((question, index) => (
              // The list is fixed for the card's life and may repeat a question, so its place is its key.
              // eslint-disable-next-line @eslint-react/no-array-index-key
              <li key={index} className="truncate">
                {question}
              </li>
            ))}
          </ol>
          {count > PREVIEW && (
            <p className="text-xs text-muted-foreground">{t('questions.preview_more', { count: count - PREVIEW })}</p>
          )}
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
            <dt className="text-muted-foreground">{t('common.collection')}</dt>
            <dd>{collection ?? ''}</dd>
            <dt className="text-muted-foreground">{t('chat.retrieval_target')}</dt>
            <dd>{t(`chat.retrieval_target.${target}`)}</dd>
            <dt className="text-muted-foreground">{t('questions.setting_filters')}</dt>
            <dd>
              {filterCount === 0
                ? t('questions.filters_none')
                : t(filterCount === 1 ? 'questions.filters_one' : 'questions.filters_other', { count: filterCount })}
            </dd>
            <dt className="text-muted-foreground">{t('questions.setting_reasoning')}</dt>
            <dd>{reasoning ? t('questions.reasoning_on') : t('questions.reasoning_off')}</dd>
          </dl>
          <p className="text-xs text-muted-foreground">{t('questions.independent_note')}</p>
        </>
      )}
      {error && (
        <p role="alert" className="text-xs text-danger">
          {error}
        </p>
      )}
      <div className="flex justify-end gap-2">
        <Button type="button" variant="ghost" size="sm" onClick={onDiscard} disabled={busy}>
          {t('questions.discard')}
        </Button>
        {questions && (
          <Button type="button" variant="primary" size="sm" onClick={onStart} disabled={busy || !collection}>
            {t('questions.start')}
          </Button>
        )}
      </div>
    </section>
  )
}
