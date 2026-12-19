import { Button } from '@infra/ui'
import { describeError } from '@/api/errorMessage'
import { useT } from '@/i18n/LanguageContext'

/** A read that failed, in catalog words: the backend's own message is never shown. */
export function ReadError({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const t = useT()
  const described = describeError(error)
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 text-sm text-danger">
      {t(described.key, described.vars)}
      {onRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          {t('findings.retry')}
        </Button>
      )}
    </div>
  )
}
