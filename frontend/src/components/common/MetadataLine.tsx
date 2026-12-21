import { ExternalLinkIcon } from '@infra/ui'
import type { MetadataPillItem } from '@/lib/referenceMetadata'

/**
 * A finding's metadata as one quiet line of text under or beside its passage.
 *
 * Unboxed on purpose: a frame around every value made a row of findings read
 * as a wall of buttons. Curation happens in referenceMetadataPills().
 */
export function MetadataLine({ items }: { items: MetadataPillItem[] }) {
  if (!items.length) return null
  return (
    <ul
      className="flex flex-wrap gap-x-1.5 text-xs leading-6 text-muted-foreground [&>li:not(:last-child)]:after:ml-1.5 [&>li:not(:last-child)]:after:content-['·']"
      data-testid="metadata-line"
    >
      {items.map((item) => (
        <li key={item.key} className="min-w-0">
          {item.href ? (
            // The arrow is drawn and driven by `href`, not typed into the
            // label, where a translator can drop it.
            <a
              href={item.href}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 break-all text-primary hover:underline"
            >
              {item.value}
              <ExternalLinkIcon className="h-3 w-3 shrink-0" />
            </a>
          ) : (
            <>
              {item.label && <span>{item.label} </span>}
              <span className="wrap-anywhere">{item.value}</span>
            </>
          )}
        </li>
      ))}
    </ul>
  )
}
