import { describe, expect, it } from 'vitest'
import { catalogs } from '@/i18n'
import { entityTypeLabel } from './entityTypeLabel'

const de = (key: keyof (typeof catalogs)['de']) => catalogs.de[key]
const en = (key: keyof (typeof catalogs)['en']) => catalogs.en[key]

describe('entityTypeLabel', () => {
  it('puts the default types into words, whatever their case', () => {
    expect(entityTypeLabel('loc', de)).toBe('Ort')
    expect(entityTypeLabel('ORG', en)).toBe('Organization')
  })

  it('shows a type it does not know as stored', () => {
    expect(entityTypeLabel('Schiffsname', de)).toBe('Schiffsname')
  })

  it('names the absence of a type in the reader\'s language', () => {
    expect(entityTypeLabel('Unlabeled', de)).toBe('Ohne Kategorie')
    expect(entityTypeLabel('', en)).toBe('No category')
    expect(entityTypeLabel(undefined, en)).toBe('No category')
  })
})
