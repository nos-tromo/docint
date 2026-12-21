import type { Strings } from '@/i18n'

// The entity type is protocol (the label the NER service was asked for, see
// DEFAULT_NER_LABELS in docint/utils/ner_client.py): only its display changes.
// A deployment can ask for other labels, and those show as stored.
const TYPE_LABEL_KEY: Partial<Record<string, keyof Strings>> = {
  bank_account: 'entities.type_bank_account',
  date: 'entities.type_date',
  event: 'entities.type_event',
  fac: 'entities.type_fac',
  group: 'entities.type_group',
  lang: 'entities.type_lang',
  loc: 'entities.type_loc',
  mail: 'entities.type_mail',
  money: 'entities.type_money',
  org: 'entities.type_org',
  person: 'entities.type_person',
  phone: 'entities.type_phone',
  time: 'entities.type_time',
  weapon: 'entities.type_weapon',
  // What the backend stores for an entity that came without a type.
  unlabeled: 'entities.type_none'
}

/**
 * An entity type in the reader's words.
 *
 * @param raw - The stored type; empty or missing reads as "no category".
 * @param t - The caller's translator.
 * @returns The display label, or the type as stored when the catalog has none.
 */
export function entityTypeLabel(raw: string | null | undefined, t: (key: keyof Strings) => string): string {
  const type = (raw ?? '').trim() || 'unlabeled'
  const key = TYPE_LABEL_KEY[type.toLowerCase()]
  return key ? t(key) : type
}
