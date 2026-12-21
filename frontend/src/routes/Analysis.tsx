import { useCallback, useEffect, useMemo, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { PageHeader } from '@infra/ui'
import { useActiveCollection } from '@/hooks/useActiveCollection'
import { useEntity, useNerGraph, useRememberEntity } from '@/hooks/useNer'
import { useReport, useReportDedupeKeys } from '@/hooks/useReports'
import { useReportStore } from '@/stores/report'
import { useUiStore } from '@/stores/ui'
import { selectEntityKeyFor, selectFiltersFor, useAnalysisUiStore } from '@/stores/analysisUi'
import { useTopicFocusStore } from '@/stores/topicFocus'
import { EntityList } from '@/components/analysis/EntityList'
import { EntityGraph } from '@/components/analysis/EntityGraph'
import { EntityFindingsTable } from '@/components/analysis/EntityFindingsTable'
import { HateSpeechTable } from '@/components/analysis/HateSpeechTable'
import { SummaryPanel } from '@/components/analysis/SummaryPanel'
import { TopicsPanel } from '@/components/analysis/TopicsPanel'
import { warmCollectionNer } from '@/api/collections'
import type { TopicSummary } from '@/api/topics'
import { useConfig } from '@/hooks/useConfig'
import { resolveGraphTopK } from '@/lib/graphTopK'
import { entityFromKey, entityKey } from '@/lib/entityKey'
import type { FindingsFilter } from '@/lib/findings'
import { ENTITY_MERGE_MODE, type NerEntityRow } from '@/api/types'
import { cn } from '@/lib/cn'
import type { Strings } from '@/i18n'
import { useT } from '@/i18n/LanguageContext'

const TAB_IDS = ['ner', 'hate', 'summary', 'topics'] as const
type Tab = (typeof TAB_IDS)[number]

const TAB_CAPTION: Record<Tab, keyof Strings> = {
  ner: 'analysis.caption_ner',
  hate: 'analysis.caption_hate',
  summary: 'analysis.caption_summary',
  topics: 'analysis.caption_topics'
}

const NER_VIEW_IDS = ['table', 'graph'] as const
type NerView = (typeof NER_VIEW_IDS)[number]

/**
 * Scroll a tab strip sideways just far enough to show its current tab.
 *
 * Only the strip moves: `scrollIntoView` would also scroll the page to it.
 *
 * @param strip - The scrolling strip holding the tabs.
 */
function revealCurrentTab(strip: HTMLElement): void {
  const tab = strip.querySelector('[aria-current]')
  if (!tab) return
  const box = strip.getBoundingClientRect()
  const rect = tab.getBoundingClientRect()
  if (rect.right > box.right) strip.scrollLeft += rect.right - box.right
  else if (rect.left < box.left) strip.scrollLeft -= box.left - rect.left
}

export function Analysis() {
  const t = useT()
  const navigate = useNavigate()
  const tab = useAnalysisUiStore((s) => s.tab)
  const setTab = useAnalysisUiStore((s) => s.setTab)
  const nerView = useAnalysisUiStore((s) => s.nerView)
  const setNerView = useAnalysisUiStore((s) => s.setNerView)
  const collection = useUiStore((s) => s.selectedCollection)
  const owner = useUiStore((s) => s.selectedOwner)
  const cfg = useConfig()
  const graphTopK = useUiStore((s) => s.graphTopK)
  const setGraphTopK = useUiStore((s) => s.setGraphTopK)
  const effectiveTopK = resolveGraphTopK(graphTopK, cfg.data)
  const graphMax = cfg.data?.graph_max_top_k ?? 500
  // Reset the node count to the deploy default by clearing the user override;
  // resolveGraphTopK then falls back to the server's graph_top_k (env
  // `NER_GRAPH_TOP_K`, default 80). Stable so it doesn't rebuild the graph sim.
  const resetGraphTopK = useCallback(() => setGraphTopK(null), [setGraphTopK])
  // Report-builder context, computed once and threaded into both analysis
  // views so each virtualized row only does a Set lookup (no per-row query).
  const activeReportId = useReportStore((s) => s.activeReportId)
  const reportDedupeKeys = useReportDedupeKeys(activeReportId)

  // What the report already holds of each entity, for the list's progress note.
  const report = useReport(activeReportId)
  const reportCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const item of report.data?.items ?? []) {
      if (item.artifact_type !== 'entity_finding') continue
      const label = String(item.snapshot?.entity_label ?? '')
      counts.set(label, (counts.get(label) ?? 0) + 1)
    }
    return counts
  }, [report.data])

  const scope = useActiveCollection()
  const filterScope = JSON.stringify(scope)
  const filters = useAnalysisUiStore(selectFiltersFor(filterScope))
  const setFilter = useAnalysisUiStore((s) => s.setFilter)
  const entitySort = useAnalysisUiStore((s) => s.entitySort)
  const setEntitySort = useAnalysisUiStore((s) => s.setEntitySort)

  // Background-warm the NER aggregate as soon as a collection is selected;
  // fire-and-forget so the slow scroll happens off the main interaction.
  useEffect(() => {
    if (!collection) return
    warmCollectionNer(collection).catch(() => {
      /* warm is best-effort */
    })
  }, [collection, owner])

  const selectedEntityKey = useAnalysisUiStore(selectEntityKeyFor(collection))
  const setEntity = useAnalysisUiStore((s) => s.setEntity)
  const rememberEntity = useRememberEntity()
  // A filter set on one entity's findings says nothing about the next one's,
  // and would open it on an empty table.
  const setSelectedEntityKey = useCallback(
    (key: string | null) => {
      setEntity(key, collection)
      setFilter(filterScope, 'entity', { q: '', document: '' })
    },
    [setEntity, setFilter, collection, filterScope]
  )
  const selectListedEntity = useCallback(
    (key: string, row: NerEntityRow) => {
      rememberEntity(key, row)
      if (key !== selectEntityKeyFor(collection)(useAnalysisUiStore.getState())) setSelectedEntityKey(key)
    },
    [rememberEntity, setSelectedEntityKey, collection]
  )

  // A key can arrive from outside this screen — a chat entity pill, a graph
  // click — built from a raw chunk surface, while the list is merged. The
  // server says which entity it names; the key is then rewritten to that
  // entity's own, so the list marks it. A key it cannot place — an entity gone
  // since the collection was ingested anew — is dropped, and the list chooses.
  const { data: foundEntity } = useEntity(selectedEntityKey)
  useEffect(() => {
    if (!selectedEntityKey || foundEntity === undefined) return
    if (foundEntity === null) {
      setEntity(null, collection)
      return
    }
    const canonical = entityKey(foundEntity.text, foundEntity.type)
    if (canonical === selectedEntityKey) return
    rememberEntity(canonical, foundEntity)
    setEntity(canonical, collection)
  }, [selectedEntityKey, foundEntity, rememberEntity, setEntity, collection])

  // The selected entity row (for highlight terms / labels / CSV), or the
  // little its key says while the server is asked, or when it knows no such entity.
  const selectedEntity = useMemo<NerEntityRow | null>(
    () => foundEntity ?? (selectedEntityKey ? entityFromKey(selectedEntityKey) : null),
    [foundEntity, selectedEntityKey]
  )

  // Graph payload is only fetched while the graph view is active.
  const graph = useNerGraph({ topKNodes: effectiveTopK, enabled: nerView === 'graph' })

  // Stable selection-key builders: an inline arrow would rebuild the graph
  // simulation (resetting its layout) on every Analysis re-render.
  const entityKeyOf = useCallback(
    (e: { text: string; type: string }) => entityKey(e.text, e.type),
    []
  )

  // The tab is remembered across sessions, so one saved while topics were on
  // reads as the entities tab while the deployment has them off.
  const topicsEnabled = cfg.data?.topics_enabled === true
  const tabIds = topicsEnabled ? TAB_IDS : TAB_IDS.filter((id) => id !== 'topics')
  const activeTab: Tab = tab === 'topics' && !topicsEnabled ? 'ner' : tab
  const tabStripRef = useRef<HTMLDivElement>(null)
  const setTopicFocus = useTopicFocusStore((s) => s.setFocus)
  // Stable, so a frame of a running topics job never re-renders the topic rows: the collection is
  // read when asked rather than closed over.
  const askInChat = useCallback(
    (topic: TopicSummary, runId: string) => {
      const { selectedCollection, selectedOwner, setCurrentSessionId } = useUiStore.getState()
      if (!selectedCollection) return
      // A topic gets a chat of its own: dropped here rather than by the chat
      // route, so the chat never shows the open session's topic first.
      setCurrentSessionId(null)
      setTopicFocus({
        collection: selectedCollection,
        owner: selectedOwner,
        runId,
        topicId: topic.id,
        label: topic.label
      })
      navigate('/chat')
    },
    [setTopicFocus, navigate]
  )

  // A remembered tab past a narrow screen's edge is scrolled into view.
  useEffect(() => {
    const strip = tabStripRef.current
    const current = strip?.querySelector('[aria-current]')
    if (!strip || !current) return
    revealCurrentTab(strip)
    if (typeof ResizeObserver === 'undefined') return
    // The web font widening the tabs, or the page's scrollbar arriving with the
    // content and narrowing the strip, can push the current tab back out.
    const observer = new ResizeObserver(() => revealCurrentTab(strip))
    observer.observe(strip)
    observer.observe(current)
    return () => observer.disconnect()
  }, [activeTab])

  const tabLabel: Record<Tab, string> = {
    ner: t('analysis.tab_ner'),
    hate: t('analysis.tab_hate'),
    summary: t('analysis.tab_summary'),
    topics: t('analysis.tab_topics')
  }
  const nerViewLabel: Record<NerView, string> = {
    table: t('entities.view_list'),
    graph: t('entities.view_graph')
  }

  // The two findings tabs fill the window, and their lists scroll inside it:
  // the filters stay in view, and there is one scrollbar to think about. The
  // graph is too tall for that, so its page scrolls like the other tabs'.
  const fillsWindow = !!collection && (activeTab === 'hate' || (activeTab === 'ner' && nerView === 'table'))
  const findingsProps = {
    collection: collection ?? '',
    reportDedupeKeys
  }
  const entityFindings = (className: string) => (
    <EntityFindingsTable
      {...findingsProps}
      className={className}
      selected={selectedEntity}
      entityMergeMode={ENTITY_MERGE_MODE}
      filter={filters.entity}
      onFilterChange={(patch: Partial<FindingsFilter>) => setFilter(filterScope, 'entity', patch)}
    />
  )

  return (
    <div className="@container h-full">
      <div
        className={cn(
          'flex flex-col space-y-4 p-8',
          // Stacked, the entity list and its findings are too much for one window, and the page scrolls.
          fillsWindow &&
            (activeTab === 'ner' ? '@4xl:h-full @4xl:min-h-[40rem]' : 'h-full min-h-[56rem] @3xl:min-h-[40rem]')
        )}
      >
        <PageHeader title={t('analysis.title')} caption={t(TAB_CAPTION[activeTab])} />
        <nav className="border-b border-border">
          {/* Scrolls rather than wraps, which would float a row's underline; the strip
              rather than each tab overlaps the border, so the scroll box clips no tab. */}
          <div ref={tabStripRef} className="-mb-px flex gap-1 overflow-x-auto [scrollbar-width:thin] sm:gap-2">
            {tabIds.map((id) => (
              <button
                key={id}
                type="button"
                aria-current={activeTab === id || undefined}
                onClick={() => setTab(id)}
                className={cn(
                  // The focus outline is drawn inside the tab, where the scrolling strip cannot clip it.
                  'shrink-0 whitespace-nowrap px-2 py-2 text-sm border-b-2 sm:px-3',
                  'focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-primary',
                  activeTab === id ? 'border-foreground' : 'border-transparent text-muted-foreground'
                )}
              >
                {tabLabel[id]}
              </button>
            ))}
          </div>
        </nav>
        {activeTab === 'ner' &&
          (!collection ? (
            <p className="text-sm text-muted-foreground">{t('entities.select_collection')}</p>
          ) : (
            // Side by side where both fit; else the list on top, shorter.
            <div className={cn('flex min-h-0 flex-1 flex-col gap-4', nerView === 'table' && '@4xl:flex-row')}>
              <div
                className={cn(
                  'flex shrink-0 flex-col gap-2 @4xl:w-72 @6xl:w-80',
                  nerView === 'table' && 'max-h-96 @4xl:max-h-none'
                )}
              >
                {/* Heads the column that picks an entity, and stays put when the graph replaces the list. */}
                <div
                  role="group"
                  aria-label={t('entities.view_group_aria')}
                  className="flex shrink-0 overflow-hidden rounded-md border border-border text-sm"
                >
                  {NER_VIEW_IDS.map((v) => (
                    <button
                      key={v}
                      type="button"
                      aria-pressed={nerView === v}
                      onClick={() => setNerView(v)}
                      className={cn(
                        'flex-1 px-3 py-1.5 text-center transition-colors',
                        nerView === v ? 'bg-muted text-foreground' : 'text-muted-foreground hover:text-foreground'
                      )}
                    >
                      {nerViewLabel[v]}
                    </button>
                  ))}
                </div>
                {nerView === 'table' && (
                  <EntityList
                    key={filterScope}
                    className="min-h-0 flex-1"
                    selectedKey={selectedEntityKey}
                    onSelect={selectListedEntity}
                    filter={filters.entities}
                    onFilterChange={(patch) => setFilter(filterScope, 'entities', patch)}
                    sort={entitySort}
                    onSortChange={setEntitySort}
                    reportCounts={reportCounts}
                  />
                )}
              </div>
              {nerView === 'table' ? (
                // Nothing chosen while the list is narrowed: it no longer chooses by itself, so say what to do.
                (selectedEntity || filters.entities.q || filters.entities.type) &&
                entityFindings('h-[44rem] min-w-0 @4xl:h-auto @4xl:flex-1')
              ) : (
                <div className="space-y-4">
                  <EntityGraph
                    nodes={graph.data?.nodes ?? []}
                    edges={graph.data?.edges ?? []}
                    selectedKey={selectedEntityKey}
                    onSelectEntity={setSelectedEntityKey}
                    keyForNode={entityKeyOf}
                    isLoading={graph.isLoading}
                    nodeCount={effectiveTopK}
                    nodeCountMax={graphMax}
                    onNodeCountChange={setGraphTopK}
                    onResetNodeCount={resetGraphTopK}
                    exportName={collection ?? undefined}
                  />
                  {entityFindings('max-h-[80vh]')}
                </div>
              )}
            </div>
          ))}
        {activeTab === 'hate' &&
          (collection ? (
            <HateSpeechTable
              // Another collection's table starts over, with nothing of this one's left open.
              key={filterScope}
              {...findingsProps}
              className="flex-1"
              filter={filters.hate}
              onFilterChange={(patch) => setFilter(filterScope, 'hate', patch)}
            />
          ) : (
            <p className="text-sm text-muted-foreground">{t('hate.select_collection')}</p>
          ))}
        {activeTab === 'summary' && <SummaryPanel reportDedupeKeys={reportDedupeKeys} />}
        {activeTab === 'topics' && <TopicsPanel onAsk={askInChat} reportDedupeKeys={reportDedupeKeys} />}
      </div>
    </div>
  )
}
