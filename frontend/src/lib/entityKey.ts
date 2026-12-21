/**
 * Entity selection keys.
 *
 * The Analysis screen names an entity by a `${text}::${type}` key. A key built
 * from a raw chunk surface — as a chat entity pill does — may spell the entity
 * differently from the merged list, so the server resolves it (`useEntity`).
 */

export interface EntityLike {
  text?: string | null
  type?: string | null
}

/**
 * Build the `${text}::${type}` selection key.
 *
 * @param text - Entity surface form.
 * @param type - Entity type label.
 * @returns The selection key.
 */
export function entityKey(text: string | null | undefined, type: string | null | undefined): string {
  return `${text ?? ''}::${type ?? ''}`
}

/**
 * Read a selection key back into the least an entity row can be.
 *
 * @param key - A `${text}::${type}` key.
 * @returns The entity with no counts, or null when the key is malformed.
 */
export function entityFromKey(key: string): { text: string; type: string; mentions: number } | null {
  const idx = key.lastIndexOf('::')
  if (idx < 0) return null
  return { text: key.slice(0, idx), type: key.slice(idx + 2), mentions: 0 }
}

/**
 * Name an entity as the backend's exports and report snapshots do, `text [TYPE]`.
 *
 * The 'Unlabeled' fallback is protocol data (it matches the backend's own
 * fallback), not UI chrome, and must stay untranslated.
 *
 * @param entity - The entity.
 * @returns The label.
 */
export function entityLabelOf(entity: EntityLike): string {
  return `${entity.text ?? ''} [${entity.type || 'Unlabeled'}]`
}
