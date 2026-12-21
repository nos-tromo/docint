import { afterEach, describe, expect, it } from 'vitest'
import { formatDate, formatTimestamp } from './formatDate'

const originalTz = process.env.TZ

afterEach(() => {
  process.env.TZ = originalTz
})

describe('formatDate', () => {
  it('writes a date the way the active language does', () => {
    expect(formatDate('2026-10-21T06:45:00Z', 'de')).toBe('21.10.2026')
    expect(formatDate('2026-10-21T06:45:00Z', 'en')).toBe('Oct 21, 2026')
  })

  it('reads the date in UTC, the day the server acts on, wherever the browser is', () => {
    // Late evening UTC is already the next day in the browser's zone here.
    process.env.TZ = 'Pacific/Kiritimati'
    expect(formatDate('2026-10-20T23:30:00Z', 'de')).toBe('20.10.2026')
  })
})

describe('formatTimestamp', () => {
  it('keeps the stored clock time wherever the browser is', () => {
    process.env.TZ = 'Pacific/Kiritimati'
    expect(formatTimestamp('2026-03-14 23:05:30', 'de')).toBe('14.03.2026, 23:05:30')
    expect(formatTimestamp('2026-03-14T23:05', 'de')).toBe('14.03.2026, 23:05')
  })

  it('drops the fraction, and invents no time for a bare date', () => {
    expect(formatTimestamp('2026-03-14 23:05:30.000000', 'de')).toBe('14.03.2026, 23:05:30')
    expect(formatTimestamp('2026-03-14', 'en')).toBe('Mar 14, 2026')
  })

  it('keeps a stored offset beside the time it belongs to', () => {
    expect(formatTimestamp('2026-03-14T23:05:30Z', 'de')).toBe('14.03.2026, 23:05:30 UTC')
    expect(formatTimestamp('2026-03-14T23:05:30+02:00', 'de')).toBe('14.03.2026, 23:05:30 UTC+02:00')
  })

  it('leaves alone what is no timestamp', () => {
    expect(formatTimestamp('gestern', 'de')).toBe('gestern')
    expect(formatTimestamp('2026-02-31', 'de')).toBe('2026-02-31')
    expect(formatTimestamp('2026-13-01', 'de')).toBe('2026-13-01')
  })
})
