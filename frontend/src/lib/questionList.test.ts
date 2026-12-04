import { describe, expect, it } from 'vitest'
import { checkQuestionList, maxQuestionTextChars, parseQuestionLines, readQuestionFile } from './questionList'

const LIMITS = { maxQuestions: 2, maxChars: 10 }

describe('parseQuestionLines', () => {
  it('splits by every editor line break, trims, and skips blank lines', () => {
    expect(parseQuestionLines('Who signed?\r\n\r\n   When?  \n\n\rWhere?\n')).toEqual(['Who signed?', 'When?', 'Where?'])
  })

  it('drops a byte-order mark and interprets nothing else', () => {
    expect(parseQuestionLines('\ufeff#harbour Which tag?\nWhen?\nWhen?')).toEqual(['#harbour Which tag?', 'When?', 'When?'])
  })
})

describe('checkQuestionList', () => {
  it('refuses a list over a limit whole, naming the limit and the first long question', () => {
    expect(checkQuestionList([], LIMITS)).toEqual({ code: 'empty' })
    expect(checkQuestionList(['a?', 'b?', 'c?'], LIMITS)).toEqual({ code: 'too_many', limit: 2 })
    expect(checkQuestionList(['short?', 'x'.repeat(11)], LIMITS)).toEqual({ code: 'too_long', limit: 10, index: 2 })
  })

  it('lets a list at its limits run', () => {
    expect(checkQuestionList(['x'.repeat(10), 'y'.repeat(10)], LIMITS)).toBeNull()
  })
})

describe('readQuestionFile', () => {
  it('reads a UTF-8 file into its questions', async () => {
    const file = new File(['\ufeffWer hat unterschrieben?\r\nWann?'], 'fragen.txt', { type: 'text/plain' })

    await expect(readQuestionFile(file, { maxQuestions: 5, maxChars: 100 })).resolves.toEqual({
      ok: true,
      name: 'fragen.txt',
      text: 'Wer hat unterschrieben?\r\nWann?',
      questions: ['Wer hat unterschrieben?', 'Wann?']
    })
  })

  it('refuses a file in a legacy encoding rather than garbling its umlauts', async () => {
    // "Wer prüft?" in Latin-1: the ü is one byte that is no UTF-8.
    const latin1 = new Uint8Array([0x57, 0x65, 0x72, 0x20, 0x70, 0x72, 0xfc, 0x66, 0x74, 0x3f])
    const file = new File([latin1], 'fragen.txt')

    await expect(readQuestionFile(file, { maxQuestions: 5, maxChars: 100 })).resolves.toEqual({
      ok: false,
      name: 'fragen.txt',
      refusal: { code: 'encoding' }
    })
  })

  it('refuses a file larger than the server accepts before splitting it', async () => {
    const file = new File(['a\n'.repeat(maxQuestionTextChars(LIMITS))], 'big.txt')

    await expect(readQuestionFile(file, LIMITS)).resolves.toMatchObject({ ok: false, refusal: { code: 'too_large' } })
  })

  it('refuses a list over a limit', async () => {
    const file = new File(['a?\nb?\nc?'], 'many.txt')

    await expect(readQuestionFile(file, LIMITS)).resolves.toMatchObject({
      ok: false,
      refusal: { code: 'too_many', limit: 2 }
    })
  })
})
