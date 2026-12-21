import { highlightSegments } from '@/lib/highlight'

/** `text` with every occurrence of `terms` marked. */
export function Highlighted({ text, terms }: { text: string; terms: string[] }) {
  return highlightSegments(text, terms).map((seg, i) =>
    seg.highlight ? (
      // eslint-disable-next-line @eslint-react/no-array-index-key
      <mark key={i} className="bg-yellow-300 text-zinc-950 rounded px-0.5">
        {seg.text}
      </mark>
    ) : (
      // eslint-disable-next-line @eslint-react/no-array-index-key
      <span key={i}>{seg.text}</span>
    )
  )
}
