import { useEffect, useId, useRef, useState } from 'react'
import { useVirtualizer } from '@tanstack/react-virtual'
import { Button, SelectMenu } from '@infra/ui'
import type { EntitySort, NerEntityRow } from '@/api/types'
import { ReadError } from '@/components/common/ReadError'
import { SearchInput } from '@/components/common/SearchInput'
import { useEntityList } from '@/hooks/useNer'
import type { Strings } from '@/i18n'
import { useT } from '@/i18n/LanguageContext'
import { cn } from '@/lib/cn'
import { entityKey, entityLabelOf } from '@/lib/entityKey'
import { entityTypeLabel } from '@/lib/entityTypeLabel'
import type { EntityListFilter } from '@/stores/analysisUi'

const SORT_LABEL: Record<EntitySort, keyof Strings> = {
  mentions: 'entities.sort_mentions',
  name: 'entities.sort_name',
  documents: 'entities.sort_documents'
}

/** The two menus over the list: small, so both fit the column side by side. */
const LIST_MENU_TRIGGER = 'text-xs text-muted-foreground hover:text-foreground'

/**
 * How long the arrow keys have to rest before the entity they reached is
 * chosen: each choice reads its findings, and stepping past one is not a read.
 */
const STEP_PAUSE_MS = 250

/** How close to the list's end a scroll reads the next page: some eight rows. */
const NEAR_END_PX = 400

interface Props {
  selectedKey: string | null
  onSelect: (key: string, row: NerEntityRow) => void
  filter: EntityListFilter
  onFilterChange: (patch: Partial<EntityListFilter>) => void
  sort: EntitySort
  onSortChange: (sort: EntitySort) => void
  /** Findings the active report holds, by entity label. */
  reportCounts: Map<string, number>
  className?: string
}

/**
 * The collection's entities as a list to work down: searched, filtered by
 * type and ordered by the server, so it reaches every entity there is.
 *
 * It is drawn as a plain column beside the findings rather than a second
 * table: one search field, two quiet menus, and rows without a frame. The
 * type menu carries the counts, its own choice's being the length of the list.
 *
 * It reads its next page by itself as its end is scrolled near, so the column
 * ends with the list and not with a control under it.
 */
export function EntityList({
  selectedKey,
  onSelect,
  filter,
  onFilterChange,
  sort,
  onSortChange,
  reportCounts,
  className
}: Props) {
  const t = useT()
  const listId = useId()
  const list = useEntityList({ q: filter.q.trim(), type: filter.type, sort })
  const pages = list.data?.pages ?? []
  const rows = pages.flatMap((page) => page.results)
  const { total = 0, types = [] } = pages[0] ?? {}
  const filtered = Boolean(filter.q.trim() || filter.type)

  // Where the arrow keys are, until the pause that makes it the selection.
  const [reached, setReached] = useState<NerEntityRow | null>(null)
  const reachedKey = reached && entityKey(reached.text, reached.type)
  const activeKey = reachedKey ?? selectedKey
  const activeIndex = rows.findIndex((row) => entityKey(row.text, row.type) === activeKey)

  useEffect(() => {
    if (!reached || !reachedKey) return
    const timer = setTimeout(() => {
      setReached(null)
      onSelect(reachedKey, reached)
    }, STEP_PAUSE_MS)
    return () => clearTimeout(timer)
  }, [reached, reachedKey, onSelect])

  // Something to read on arrival: the list's first entity, unless one is chosen.
  const first = rows[0]
  const choosesFirst = !selectedKey && !filtered && !list.isPlaceholderData && first !== undefined
  useEffect(() => {
    if (choosesFirst) onSelect(entityKey(first.text, first.type), first)
  }, [choosesFirst, first, onSelect])

  const scrollRef = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 50,
    overscan: 10
  })

  // Only a scroll reads on: a full page is always taller than the list. A
  // page that failed waits for its retry instead of being asked for again.
  const canReadOn = list.hasNextPage && !list.isFetching && !list.isError
  const onScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget
    if (canReadOn && el.scrollHeight - el.scrollTop - el.clientHeight <= NEAR_END_PX) void list.fetchNextPage()
  }

  const choose = (row: NerEntityRow) => {
    setReached(null)
    onSelect(entityKey(row.text, row.type), row)
  }
  const step = (index: number) => {
    const target = Math.max(0, Math.min(rows.length - 1, index))
    if (index >= rows.length && canReadOn) void list.fetchNextPage()
    setReached(rows[target])
    virtualizer.scrollToIndex(target)
  }
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (rows.length === 0) return
    if (e.key === 'ArrowDown') step(activeIndex + 1)
    else if (e.key === 'ArrowUp') step(activeIndex - 1)
    else if (e.key === 'Home') step(0)
    else if (e.key === 'End') step(rows.length - 1)
    else if (e.key === 'Enter' && reached) choose(reached)
    else return
    e.preventDefault()
  }

  if (list.isError && rows.length === 0) {
    return <ReadError error={list.error} onRetry={() => void list.refetch()} />
  }
  if (!list.data) return <p className="text-sm text-muted-foreground">{t('entities.loading')}</p>
  if (total === 0 && !filtered) return <p className="text-sm text-muted-foreground">{t('entities.empty')}</p>

  const listed = types.reduce((sum, { count }) => sum + count, 0)
  // The chosen type stays in its menu when a search leaves it nothing.
  const offered =
    !filter.type || types.some(({ type }) => type === filter.type) ? types : [...types, { type: filter.type, count: 0 }]

  return (
    // `relative`: the sr-only count must stay inside the column.
    <div className={cn('relative flex min-h-0 flex-col gap-2', className)}>
      <SearchInput label={t('entities.search')} value={filter.q} onChange={(q) => onFilterChange({ q })} />
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 px-1">
        <SelectMenu
          label={t('entities.category_label')}
          className="min-w-0"
          triggerClassName={LIST_MENU_TRIGGER}
          options={[
            { value: '', label: `${t('entities.category_any')} (${listed})` },
            ...offered.map(({ type, count }) => ({ value: type, label: `${entityTypeLabel(type, t)} (${count})` }))
          ]}
          value={filter.type}
          onChange={(type) => onFilterChange({ type })}
        />
        <SelectMenu
          label={t('findings.sort')}
          align="end"
          className="shrink-0"
          triggerClassName={LIST_MENU_TRIGGER}
          options={(Object.keys(SORT_LABEL) as EntitySort[]).map((value) => ({ value, label: t(SORT_LABEL[value]) }))}
          value={sort}
          onChange={(value) => onSortChange(value as EntitySort)}
        />
      </div>
      {rows.length === 0 ? (
        <div className="flex flex-wrap items-center gap-3 px-1 text-sm text-muted-foreground">
          {t('entities.none_match')}
          <Button variant="secondary" size="sm" onClick={() => onFilterChange({ q: '', type: '' })}>
            {t('findings.reset')}
          </Button>
        </div>
      ) : (
        // The rule closes the list where the findings table's frame ends.
        <div className="flex min-h-0 flex-col border-b border-border">
          <div
            ref={scrollRef}
            role="listbox"
            tabIndex={0}
            aria-label={t('entities.list_aria')}
            aria-activedescendant={activeIndex >= 0 ? `${listId}-${activeIndex}` : undefined}
            onKeyDown={onKeyDown}
            onScroll={onScroll}
            className="relative min-h-0 overflow-y-auto rounded-md focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-primary"
            data-testid="entity-list-scroll"
          >
            <div role="presentation" className="relative" style={{ height: `${virtualizer.getTotalSize()}px` }}>
              {virtualizer.getVirtualItems().map((item) => {
                const row = rows[item.index]
                const active = item.index === activeIndex
                const inReport = reportCounts.get(entityLabelOf(row)) ?? 0
                const documents = row.source_count ?? 0
                return (
                  <div
                    key={item.key}
                    id={`${listId}-${item.index}`}
                    role="option"
                    aria-selected={active}
                    aria-posinset={item.index + 1}
                    aria-setsize={total}
                    onClick={() => choose(row)}
                    className={cn(
                      'absolute left-0 right-0 cursor-pointer rounded-md px-2.5 py-1.5',
                      active ? 'bg-muted' : 'hover:bg-muted/50'
                    )}
                    // Two pixels short of its slot, which is the gap between two rows.
                    style={{ height: `${item.size - 2}px`, transform: `translateY(${item.start}px)` }}
                  >
                    <div className="flex items-baseline gap-2 text-sm">
                      <span className={cn('min-w-0 flex-1 truncate', active && 'font-medium')} title={row.text}>
                        {row.text}
                      </span>
                      <span
                        className="shrink-0 text-xs tabular-nums text-muted-foreground"
                        title={t('entities.mentions', { count: row.mentions })}
                      >
                        {row.mentions}
                      </span>
                    </div>
                    <div className="truncate text-xs text-muted-foreground">
                      {entityTypeLabel(row.type, t)}
                      {' · '}
                      {t(documents === 1 ? 'table.documents_one' : 'table.documents_other', { count: documents })}
                      {inReport > 0 && ` · ${t('findings.in_report', { count: inReport })}`}
                    </div>
                  </div>
                )
              })}
            </div>
            {list.isFetchingNextPage && (
              <p role="presentation" className="px-2.5 py-1.5 text-xs text-muted-foreground">
                {t('common.loading_ellipsis')}
              </p>
            )}
          </div>
          {list.isError && (
            <div className="shrink-0 px-2.5 pt-2">
              <ReadError
                error={list.error}
                onRetry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())}
              />
            </div>
          )}
        </div>
      )}
      <p className="sr-only" aria-live="polite">
        {t(total === 1 ? 'entities.count_one' : 'entities.count_other', { count: total })}
      </p>
    </div>
  )
}
