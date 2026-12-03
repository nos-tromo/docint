import { describe, it, expect, vi } from 'vitest'
import {
  analysisReportItem,
  chatAnswerItem,
  chatAnswerSnapshot,
  chatReportItems,
  chunkTextOf,
  dedupeSources,
  turnAnalyses,
  type ReportableTurn,
  entityFindingSnapshot,
  hasImageParts,
  hateSpeechSnapshot,
  summarySnapshot,
  topicsSnapshot,
  translatableTextOf
} from './reportSnapshots'
import type { HateSpeechRow, NerSourceRow } from '@/api/types'
import type { TopicsOverview } from '@/api/topics'

describe('reportSnapshots', () => {
  it('chatAnswerSnapshot builds a type-prefixed dedupe key and freezes sources', () => {
    const input = chatAnswerSnapshot({
      sessionId: 's1',
      turnIdx: 2,
      userText: 'q',
      modelResponse: 'a',
      sources: [{ filename: 'f.pdf', page: 3, score: 0.5, text: 'body' }]
    })
    expect(input.artifact_type).toBe('chat_answer')
    expect(input.dedupe_key).toBe('chat:s1:2')
    expect(input.snapshot.turn_idx).toBe(2)
    const sources = input.snapshot.sources as Record<string, unknown>[]
    expect(sources[0]).toMatchObject({ filename: 'f.pdf', page: 3, text: 'body' })
  })

  it('entityFindingSnapshot dedupes by chunk_id and keeps every entity', () => {
    const row: NerSourceRow = {
      chunk_id: 'c1',
      chunk_text: 'Acme & Bob',
      filename: 'a.pdf',
      page: 1,
      entities: [
        { text: 'Acme', type: 'ORG' },
        { text: 'Bob', type: 'PERSON' }
      ]
    }
    const input = entityFindingSnapshot(row, 'Acme [ORG]')
    expect(input.artifact_type).toBe('entity_finding')
    expect(input.dedupe_key).toBe('entity:c1')
    expect(input.snapshot.entity_label).toBe('Acme [ORG]')
    expect((input.snapshot.entities as Record<string, unknown>[]).length).toBe(2)
  })

  it('hateSpeechSnapshot dedupes by chunk_id with a hate prefix', () => {
    const row: HateSpeechRow = { chunk_id: 'c9', category: 'slur', confidence: 'high', reason: 'r', chunk_text: 't' }
    const input = hateSpeechSnapshot(row)
    expect(input.artifact_type).toBe('hate_speech_finding')
    expect(input.dedupe_key).toBe('hate:c9')
    expect(input.snapshot.category).toBe('slur')
  })

  it('summarySnapshot dedupes by collection', () => {
    const input = summarySnapshot({ collection: 'docs', text: 'overview' })
    expect(input.artifact_type).toBe('summary')
    expect(input.dedupe_key).toBe('summary:docs')
    expect(input.snapshot.text).toBe('overview')
  })

  it('topicsSnapshot freezes the whole run as one item keyed by collection', () => {
    const overview: TopicsOverview = {
      run_id: 'run-1',
      created_at: '2026-01-01T00:00:00+00:00',
      updated_at: '2026-01-02T00:00:00+00:00',
      embed_model: 'embed-small',
      embed_model_changed: false,
      coverage: { total: 50, assigned: 40, unassigned: 10, pending: 2 },
      topics: [
        {
          id: 1,
          label: 'Hives and honey',
          description: 'Keepers tend hives. Honey is harvested late in summer.',
          keywords: [
            ['hive', 0.5],
            ['honey', 0.4],
            ['wax', 0.3],
            ['queen', 0.2],
            ['swarm', 0.1],
            ['smoke', 0.05]
          ],
          size: 40,
          share: 0.8,
          origin: 'build',
          added_at: '2026-01-01T00:00:00+00:00',
          first_seen: null,
          last_seen: null
        }
      ]
    }

    const input = topicsSnapshot({ collection: 'docs', overview })

    expect(input.artifact_type).toBe('topics')
    expect(input.dedupe_key).toBe('topics:docs')
    expect(input.snapshot).toEqual({
      collection: 'docs',
      run_id: 'run-1',
      run_updated_at: '2026-01-02T00:00:00+00:00',
      coverage: { total: 50, assigned: 40 },
      topics: [
        {
          id: 1,
          label: 'Hives and honey',
          keywords: ['hive', 'honey', 'wax', 'queen', 'swarm'],
          size: 40,
          share: 0.8,
          description: 'Keepers tend hives. Honey is harvested late in summer.'
        }
      ]
    })
  })

  it('the same chunk gets distinct dedupe keys across artifact types', () => {
    const entity = entityFindingSnapshot({ chunk_id: 'x' }, 'X [ORG]')
    const hate = hateSpeechSnapshot({ chunk_id: 'x' })
    expect(entity.dedupe_key).toBe('entity:x')
    expect(hate.dedupe_key).toBe('hate:x')
    expect(entity.dedupe_key).not.toBe(hate.dedupe_key)
  })

  it('chatAnswerSnapshot carries image identity so the server can freeze a thumbnail', () => {
    const input = chatAnswerSnapshot({
      sessionId: 's1',
      turnIdx: 0,
      userText: 'q',
      modelResponse: 'a',
      sources: [
        { filename: 'fig.png', text: 'caption', image_id: 'img-1', image_collection: 'docs_images', file_hash: 'h1' },
        { filename: 'a.pdf', page: 2, text: 'prose' }
      ]
    })
    const sources = input.snapshot.sources as Record<string, unknown>[]
    expect(sources[0]).toMatchObject({ image_id: 'img-1', image_collection: 'docs_images', file_hash: 'h1' })
    expect(sources[1]).not.toHaveProperty('image_id')
    expect(sources[1]).not.toHaveProperty('image_collection')
  })

  it('chatAnswerSnapshot carries the citation number, and never invents one', () => {
    const input = chatAnswerSnapshot({
      sessionId: 's1',
      turnIdx: 0,
      userText: 'q',
      modelResponse: 'a',
      sources: [
        { filename: 'fig.png', text: 'caption', citation_index: 2 },
        { filename: 'late.png', text: 'never reached the prompt' }
      ]
    })
    const sources = input.snapshot.sources as Record<string, unknown>[]
    expect(sources[0].citation_index).toBe(2)
    expect(sources[1]).not.toHaveProperty('citation_index')
  })

  it('chunkTextOf prefers chunk_text, falls back to text, and trims', () => {
    // One derivation for display, the translate POST and the store key, so a
    // batch looks a translation up by what the row stored it under.
    expect(chunkTextOf({ chunk_text: '  flagged line  ', text: 'other' })).toBe('flagged line')
    expect(chunkTextOf({ text: '  fallback line ' })).toBe('fallback line')
    expect(chunkTextOf({ chunk_text: null, text: null })).toBe('')
    expect(chunkTextOf({})).toBe('')
  })

  it('finding snapshots carry image identity only when the row has one', () => {
    const withImage = entityFindingSnapshot({ chunk_id: 'c1', image_id: 'img-9' }, 'X [ORG]')
    const withoutImage = hateSpeechSnapshot({ chunk_id: 'c2' })
    expect(withImage.snapshot.image_id).toBe('img-9')
    expect(withoutImage.snapshot).not.toHaveProperty('image_id')
    expect(hateSpeechSnapshot({ chunk_id: 'c3', image_id: 'kf-1' }).snapshot.image_id).toBe('kf-1')
  })

  it('hate-speech snapshots freeze what the verdict was judged from, when the row says', () => {
    expect(hateSpeechSnapshot({ chunk_id: 'c4', basis: 'image' }).snapshot.basis).toBe('image')
    expect(hateSpeechSnapshot({ chunk_id: 'c5' }).snapshot).not.toHaveProperty('basis')
  })

  it('translatableTextOf sends an image only its printed words, and a text finding its chunk', () => {
    // The description and tags are docint's own words, already in the reader's
    // language; the printed words are the image's.
    const image = {
      chunk_text: 'PRINTED WORDS\n\nA poster in a square',
      ocr_text: '  PRINTED WORDS ',
      image_description: 'A poster in a square'
    }
    expect(hasImageParts(image)).toBe(true)
    expect(translatableTextOf(image)).toBe('PRINTED WORDS')
    // An image with nothing printed in it has nothing to translate.
    expect(translatableTextOf({ chunk_text: 'A poster', image_description: 'A poster' })).toBe('')
    expect(hasImageParts({ image_tags: [' '] })).toBe(false)
    expect(translatableTextOf({ chunk_text: '  plain line ' })).toBe('plain line')
  })

  it('finding snapshots freeze the parts of an image apart, and leave a text finding byte-identical', () => {
    const parts = { ocr_text: 'PRINTED', image_description: 'A poster', image_tags: ['poster'] }
    const entity = entityFindingSnapshot({ chunk_id: 'c6', chunk_text: 'PRINTED\n\nA poster', ...parts }, 'X [ORG]')
    const hate = hateSpeechSnapshot({ chunk_id: 'c7', chunk_text: 'PRINTED\n\nA poster', ...parts })
    for (const snap of [entity.snapshot, hate.snapshot]) {
      expect(snap).toMatchObject(parts)
      expect(snap.chunk_text).toBe('PRINTED\n\nA poster')
    }
    expect(hateSpeechSnapshot({ chunk_id: 'c8', image_description: 'A poster' }).snapshot).not.toHaveProperty(
      'ocr_text'
    )
    for (const snap of [entityFindingSnapshot({ chunk_id: 'c9' }, 'X').snapshot, hateSpeechSnapshot({ chunk_id: 'c9' }).snapshot]) {
      expect(snap).not.toHaveProperty('ocr_text')
      expect(snap).not.toHaveProperty('image_description')
      expect(snap).not.toHaveProperty('image_tags')
    }
  })

  it('analysisReportItem names the analysis by its id alone', () => {
    expect(analysisReportItem('a1')).toEqual({
      artifact_type: 'analysis',
      dedupe_key: 'analysis:a1',
      snapshot: { analysis_id: 'a1' }
    })
  })
})

/** A finished, saved answer; tests vary one field at a time. */
function answered(overrides: Partial<ReportableTurn> = {}): ReportableTurn {
  return { user: 'Who signed?', assistant: 'Alice [1].', done: true, meta: { sources: [] }, ...overrides }
}

describe('dedupeSources', () => {
  it('drops an image source that only duplicates a resolvable sibling, keeping distinct chunks', () => {
    const kept = dedupeSources([
      { filename: 'img.jpg', file_hash: 'h1', text: 'A' },
      { filename: 'img.jpg', text: 'B' },
      { filename: 'doc.pdf', file_hash: 'h2', page: 3, text: 'first' },
      { filename: 'doc.pdf', file_hash: 'h2', page: 7, text: 'second' },
      { filename: 'doc.pdf', file_hash: 'h2', page: 7, text: 'second' }
    ])
    expect(kept.map((s) => [s.filename, s.page ?? null, s.text])).toEqual([
      ['img.jpg', null, 'A'],
      ['doc.pdf', 3, 'first'],
      ['doc.pdf', 7, 'second']
    ])
  })
})

describe('chatAnswerItem', () => {
  it('builds exactly the snapshot the per-answer toggle always sent', () => {
    const sources = [
      { filename: 'img.jpg', file_hash: 'h1', text: 'A', citation_index: 1 },
      { filename: 'img.jpg', text: 'B' }
    ]
    expect(chatAnswerItem(answered({ meta: { sources } }), 's1', 2)).toEqual(
      chatAnswerSnapshot({
        sessionId: 's1',
        turnIdx: 2,
        userText: 'Who signed?',
        modelResponse: 'Alice [1].',
        sources: [sources[0]]
      })
    )
  })

  it('keys a stateless answer by its own id, not by the session', () => {
    expect(chatAnswerItem(answered({ unsavedId: 'k1' }), 's1', 0)?.dedupe_key).toBe('chat:stateless-k1:0')
    expect(chatAnswerItem(answered({ unsavedId: 'k1' }), undefined, 0)?.dedupe_key).toBe('chat:stateless-k1:0')
  })

  it('is null for a turn that is unfinished, failed, empty, or saved nowhere', () => {
    expect(chatAnswerItem(answered({ done: false }), 's1', 0)).toBeNull()
    expect(chatAnswerItem(answered({ error: 'The stream ended.' }), 's1', 0)).toBeNull()
    expect(chatAnswerItem(answered({ assistant: '' }), 's1', 0)).toBeNull()
    expect(chatAnswerItem(answered(), undefined, 0)).toBeNull()
    expect(chatAnswerItem(answered(), 's1', undefined)).toBeNull()
  })
})

describe('turnAnalyses', () => {
  it('keeps only entries that carry an id', () => {
    const analyses = [{ id: 'a1' }, null, { title: 'no id' }] as unknown as NonNullable<ReportableTurn['meta']>['analyses']
    expect(turnAnalyses({ meta: { sources: [], analyses } }).map((a) => a.id)).toEqual(['a1'])
    expect(turnAnalyses({ meta: null })).toEqual([])
  })
})

describe('chatReportItems', () => {
  it('lists each answer, then the analyses it kept, in transcript order', () => {
    const turns = [
      answered({ meta: { sources: [], analyses: [{ id: 'a1' }, { id: 'a2' }] as never } }),
      answered({ user: 'When?', assistant: 'In May.' })
    ]
    expect(chatReportItems(turns, () => 's1').map((item) => item.dedupe_key)).toEqual([
      'chat:s1:0',
      'analysis:a1',
      'analysis:a2',
      'chat:s1:1'
    ])
  })

  it('skips a failed turn but keeps its place, as the per-answer toggles count it', () => {
    const turns = [answered(), answered({ error: 'The stream ended.' }), answered({ user: 'When?', assistant: 'In May.' })]
    expect(chatReportItems(turns, () => 's1').map((item) => item.dedupe_key)).toEqual(['chat:s1:0', 'chat:s1:2'])
  })

  it('asks the caller for each turn’s session and keys stateless turns by their own id', () => {
    const turns = [answered({ unsavedId: 'k1' }), answered()]
    const sessionIdOf = vi.fn(() => 's1')
    expect(chatReportItems(turns, sessionIdOf).map((item) => item.dedupe_key)).toEqual([
      'chat:stateless-k1:0',
      'chat:s1:1'
    ])
    expect(sessionIdOf).toHaveBeenCalledTimes(2)
  })

  it('is empty for a transcript with nothing to add', () => {
    expect(chatReportItems([answered({ done: false })], () => 's1')).toEqual([])
  })
})
