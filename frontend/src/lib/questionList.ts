/**
 * A question list as a text file holds it: one question per line.
 *
 * Mirrors `docint/utils/question_list.py`, so the preview counts what the
 * server will run. The server splits the file again and its count is the one
 * the run keeps; this copy only lets a list be checked before it is sent.
 */

/** Line breaks as a text editor writes them. */
const LINE_BREAK = /\r\n|\r|\n/

/**
 * Split a question list into its questions: a byte-order mark dropped, lines
 * trimmed, blank ones skipped, nothing else interpreted.
 *
 * @param text - The file's text.
 * @returns The questions, in the file's order.
 */
export function parseQuestionLines(text: string): string[] {
  const body = text.startsWith('\ufeff') ? text.slice(1) : text
  return body
    .split(LINE_BREAK)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
}

/** The limits a run is held to, as `GET /config` advertises them. */
export interface QuestionListLimits {
  maxQuestions: number
  maxChars: number
}

/** Shipped defaults, until `GET /config` lands; they mirror the backend's. */
export const QUESTION_LIST_LIMITS_FALLBACK: QuestionListLimits = { maxQuestions: 100, maxChars: 2000 }

/** Why a list cannot be run, by the code the server answers with too. */
export type QuestionListRefusal =
  | { code: 'empty' }
  | { code: 'too_many'; limit: number }
  | { code: 'too_long'; limit: number; index: number }
  | { code: 'encoding' }
  | { code: 'too_large' }

/**
 * Hold a list to the limits, refusing it whole rather than cutting it.
 *
 * @param questions - The questions.
 * @param limits - The limits in force.
 * @returns Why it cannot run, or `null` when it can.
 */
export function checkQuestionList(questions: string[], limits: QuestionListLimits): QuestionListRefusal | null {
  if (questions.length === 0) return { code: 'empty' }
  if (questions.length > limits.maxQuestions) return { code: 'too_many', limit: limits.maxQuestions }
  const long = questions.findIndex((question) => question.length > limits.maxChars)
  if (long >= 0) return { code: 'too_long', limit: limits.maxChars, index: long + 1 }
  return null
}

/**
 * Most characters a file may hold, as the server's request model bounds it:
 * every question at its limit, with room for blank lines between.
 *
 * @param limits - The limits in force.
 * @returns The bound.
 */
export function maxQuestionTextChars(limits: QuestionListLimits): number {
  return limits.maxQuestions * (limits.maxChars + 2) * 2
}

/** A picked file, read: its text and questions, or why it cannot run. */
export type ReadQuestionFile =
  | { ok: true; name: string; text: string; questions: string[] }
  | { ok: false; name: string; refusal: QuestionListRefusal }

/**
 * Read a picked file as UTF-8 and check it.
 *
 * Decoding is strict: a file saved in a legacy encoding is refused, since its
 * umlauts would otherwise reach the model as replacement characters.
 *
 * @param file - The picked file.
 * @param limits - The limits in force.
 * @returns The text and questions, or the refusal.
 */
export async function readQuestionFile(file: File, limits: QuestionListLimits): Promise<ReadQuestionFile> {
  let text: string
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
  } catch {
    return { ok: false, name: file.name, refusal: { code: 'encoding' } }
  }
  if (text.length > maxQuestionTextChars(limits)) {
    return { ok: false, name: file.name, refusal: { code: 'too_large' } }
  }
  const questions = parseQuestionLines(text)
  const refusal = checkQuestionList(questions, limits)
  return refusal ? { ok: false, name: file.name, refusal } : { ok: true, name: file.name, text, questions }
}
