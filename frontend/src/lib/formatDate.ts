import type { Lang } from '@/i18n'

/** One formatter per language: building an `Intl` formatter costs far more than using one. */
const FORMATS = new Map<Lang, Intl.DateTimeFormat>()

/**
 * A server timestamp as a calendar date, written the way the active language
 * writes dates.
 *
 * Pinned to UTC: a deletion date is the day the server acts on, and reading it
 * in the browser's zone would move it a day for anyone east or west of it.
 */
export function formatDate(iso: string, lang: Lang): string {
  let format = FORMATS.get(lang)
  if (!format) {
    format = new Intl.DateTimeFormat(lang, { dateStyle: 'medium', timeZone: 'UTC' })
    FORMATS.set(lang, format)
  }
  return format.format(new Date(iso))
}

/** A stored timestamp: a date, then maybe a time, a fraction and an offset. */
const TIMESTAMP = /^(\d{4})-(\d\d)-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d)(?:\.\d+)?)?\s*(Z|[+-]\d\d:?\d\d)?)?$/

const TIME_FORMATS = new Map<string, Intl.DateTimeFormat>()

/**
 * A timestamp from ingested data, written the way the active language writes it.
 *
 * It is evidence, so only its notation changes: the clock time is the one
 * stored, never moved into the browser's zone, and a stored offset stays
 * beside it. Anything that is not a timestamp comes back as it is.
 *
 * @param raw - The stored value.
 * @param lang - The active language.
 * @returns The timestamp as that language writes it, or `raw`.
 */
export function formatTimestamp(raw: string, lang: Lang): string {
  const match = TIMESTAMP.exec(raw.trim())
  if (!match) return raw
  const [, year, month, day, hour, minute, second, offset] = match
  const date = new Date(
    Date.UTC(Number(year), Number(month) - 1, Number(day), Number(hour ?? 0), Number(minute ?? 0), Number(second ?? 0))
  )
  // Date.UTC carries an impossible day over into the next month.
  if (date.getUTCMonth() !== Number(month) - 1 || date.getUTCDate() !== Number(day)) return raw
  const timeStyle = hour === undefined ? undefined : second === undefined ? 'short' : 'medium'
  const key = `${lang} ${timeStyle}`
  let format = TIME_FORMATS.get(key)
  if (!format) {
    format = new Intl.DateTimeFormat(lang, { dateStyle: 'medium', timeStyle, timeZone: 'UTC' })
    TIME_FORMATS.set(key, format)
  }
  const written = format.format(date)
  return offset ? `${written} ${offset === 'Z' ? 'UTC' : `UTC${offset}`}` : written
}
