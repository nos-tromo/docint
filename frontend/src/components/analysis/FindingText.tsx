import { ClampedText, matchIsClamped } from '@/components/common/ClampedText'
import { Highlighted } from '@/components/common/Highlighted'
import { ImageTextParts } from '@/components/common/ImageTextParts'
import type { Translatable } from '@/hooks/useTranslatable'
import { useT } from '@/i18n/LanguageContext'
import { chunkTextOf, hasImageParts } from '@/lib/reportSnapshots'

interface Props {
  row: Parameters<typeof chunkTextOf>[0] & Parameters<typeof hasImageParts>[0]
  /** What is marked in the text: the search, and the entity where there is one. */
  terms: string[]
  /** A long text whose match would be hidden starts open. */
  searchTerm: string
  translation: Translatable
}

/** A finding's text, or its translation in its place, with any note on translating it. */
export function FindingText({ row, terms, searchTerm, translation: state }: Props) {
  const t = useT()
  const text = chunkTextOf(row)
  return (
    <>
      {hasImageParts(row) ? (
        <ImageTextParts
          parts={row}
          ocrTranslation={state.translation}
          renderText={(part) => <Highlighted text={part} terms={terms} />}
          searchTerm={searchTerm}
        />
      ) : text ? (
        <>
          {state.shown && <div className="text-xs leading-6 text-muted-foreground">{t('common.translation')}</div>}
          <ClampedText
            length={(state.translation ?? text).length}
            startExpanded={state.translation == null && matchIsClamped(text, searchTerm)}
          >
            {state.translation ?? <Highlighted text={text} terms={terms} />}
          </ClampedText>
        </>
      ) : (
        <span className="text-xs text-muted-foreground">{t('common.chunk_text_unavailable')}</span>
      )}
      {state.failed && (
        <div className="mt-1 text-xs text-muted-foreground">{t('common.translation_unavailable')}</div>
      )}
      {state.sameLanguage && (
        <div className="mt-1 text-xs text-muted-foreground">{t('common.translation_same_language')}</div>
      )}
    </>
  )
}
