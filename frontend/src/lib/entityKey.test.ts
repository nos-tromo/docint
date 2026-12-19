import { describe, it, expect } from 'vitest'
import { entityFromKey, entityKey, entityLabelOf } from './entityKey'

describe('entityKey', () => {
  it('builds the text::type shorthand the analysis screen indexes by', () => {
    expect(entityKey('Acme Corp', 'ORG')).toBe('Acme Corp::ORG')
  })

  it('tolerates missing parts rather than producing undefined', () => {
    expect(entityKey(null, 'ORG')).toBe('::ORG')
    expect(entityKey('Acme Corp', undefined)).toBe('Acme Corp::')
  })
})

describe('entityFromKey', () => {
  it('reads the surface and type back out of a key', () => {
    expect(entityFromKey('Acme Corp::ORG')).toEqual({ text: 'Acme Corp', type: 'ORG', mentions: 0 })
  })

  it('splits at the last separator, since a name may hold one', () => {
    expect(entityFromKey('std::vector::CODE')).toMatchObject({ text: 'std::vector', type: 'CODE' })
  })

  it('returns null for a string that is no key', () => {
    expect(entityFromKey('Acme Corp')).toBeNull()
  })
})

describe('entityLabelOf', () => {
  it('names an entity as the report snapshots do', () => {
    expect(entityLabelOf({ text: 'Acme Corp', type: 'ORG' })).toBe('Acme Corp [ORG]')
    expect(entityLabelOf({ text: 'Acme Corp', type: '' })).toBe('Acme Corp [Unlabeled]')
  })
})
