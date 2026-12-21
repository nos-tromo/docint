import { useEffect, useRef, type KeyboardEvent } from 'react'

const STOP = '[data-finding-stop]'

/** The rows and document headings on screen, in reading order. */
const stopsIn = (root: HTMLElement) => [...root.querySelectorAll<HTMLElement>(STOP)]

/** Open or close what a row or heading can unfold, leaving what is already so. */
function unfold(stop: HTMLElement, open: boolean): void {
  const toggles = stop.dataset.findingStop === 'heading' ? 'button[aria-expanded]' : 'button[data-clamp]'
  for (const toggle of stop.querySelectorAll<HTMLButtonElement>(toggles)) {
    if (toggle.getAttribute('aria-expanded') !== String(open)) toggle.click()
  }
}

/**
 * Work through a findings table by keyboard.
 *
 * Up and down (or k and j) move between findings and document headings, Enter
 * or Space decides the finding or opens the document, right and left unfold
 * and fold. Every key presses the control the row already has, so a decision
 * made by keyboard is the one a click makes. Going on from the last loaded
 * finding reads the next page and continues in it.
 *
 * Focus itself is the cursor, so a click into a row sets where the keys go on.
 *
 * @param root - The table, its scrolling list and the control below it, once it is on screen.
 * @param hidesAdded - Whether a finding leaves the list once it is added; the
 *   cursor then goes to the next one.
 * @returns The key handler for that element.
 */
export function useFindingKeys(
  root: HTMLElement | null,
  hidesAdded: boolean
): (event: KeyboardEvent<HTMLElement>) => void {
  // What to do once the list has changed under the cursor.
  const pendingRef = useRef<
    { from: HTMLElement; then: 'advance' } | { from: HTMLElement; then: 'replace'; next: HTMLElement[] } | null
  >(null)

  useEffect(() => {
    if (!root) return
    const observer = new MutationObserver(() => {
      const waiting = pendingRef.current
      if (!waiting) return
      const focused = document.activeElement
      if (waiting.then === 'replace') {
        if (waiting.from.isConnected) return
        pendingRef.current = null
        // Only a cursor lost with its row is put back, never one moved since.
        if (focused && focused !== document.body) return
        waiting.next.find((stop) => stop.isConnected)?.focus()
        return
      }
      if (focused !== waiting.from) {
        pendingRef.current = null
        return
      }
      const stops = stopsIn(root)
      const next = stops[stops.indexOf(waiting.from) + 1]
      if (next?.dataset.findingStop !== 'row') return
      pendingRef.current = null
      next.focus()
    })
    observer.observe(root, { childList: true, subtree: true })
    return () => observer.disconnect()
  }, [root])

  return (event) => {
    if (!root || event.altKey || event.ctrlKey || event.metaKey) return
    const target = event.target as HTMLElement
    const stops = stopsIn(root)
    const current = target.closest<HTMLElement>(STOP)
    const index = current ? stops.indexOf(current) : -1

    const move = (step: 1 | -1) => {
      if (!current) {
        // Coming from the list itself: start at what is in view.
        const top = root.getBoundingClientRect().top
        ;(stops.find((stop) => stop.getBoundingClientRect().top >= top) ?? stops[0])?.focus()
        return
      }
      const next = stops[index + step]
      const endsList = step === 1 && current.dataset.findingStop === 'row' && next?.dataset.findingStop !== 'row'
      const more = endsList
        ? current.closest('[data-finding-list]')?.querySelector<HTMLButtonElement>('button[data-load-more]')
        : null
      if (more) {
        current.focus()
        pendingRef.current = { from: current, then: 'advance' }
        more.click()
        return
      }
      next?.focus()
    }

    // A button or link keeps its own Enter and Space.
    const onStop = current !== null && target === current
    switch (event.key) {
      case 'ArrowDown':
      case 'j':
        move(1)
        break
      case 'ArrowUp':
      case 'k':
        move(-1)
        break
      case 'ArrowRight':
      case 'ArrowLeft':
        if (!current) return
        unfold(current, event.key === 'ArrowRight')
        break
      case 'Enter':
      case ' ':
        if (!current) return
        if (hidesAdded && (onStop || target.closest('[data-report-toggle]'))) {
          pendingRef.current = {
            from: current,
            then: 'replace',
            next: [...stops.slice(index + 1), ...stops.slice(0, index).reverse()]
          }
        }
        if (!onStop) return
        if (event.repeat) break
        current
          .querySelector<HTMLButtonElement>(
            current.dataset.findingStop === 'heading' ? 'button[aria-expanded]' : 'button[data-report-toggle]'
          )
          ?.click()
        break
      default:
        return
    }
    event.preventDefault()
  }
}
