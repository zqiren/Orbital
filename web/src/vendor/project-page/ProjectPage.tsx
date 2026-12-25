// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project page: what a project holds, the one body of code the Orbit
// plugin's dashboard and the Orbital app both show (README.md). The picture
// is the page: between the project's name and one quiet line of navigation,
// the tree (or the orbit) takes all the room; the figures sit over its
// top-left corner (the token total since the first day, what today added and
// a thin line of its growth, sessions per agent, learnings, what a new
// session loads, the day its history starts). The tree stands on the four
// memory files, drawn as its roots (a root clicked opens its file). The line
// under the picture: the host's own items, and 产出 at its end, which raises
// the artifact list as a sheet over the picture's lower part (Esc or a press
// outside lowers it); with the orbit up, the four memory files come back to
// its start. A project with no artifact yet still has its tree: a bare stem on
// its roots, with its agents' marks (pictures() in model.ts). The tree grows
// in once when the page opens.
//
// Every number is the server's recorded figure or absent (model.ts).

import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent, type ReactNode, type RefObject } from 'react';
import type { MemoryKey, PageArtifact, ProjectPageData } from './data.ts';
import type { PageTab, ProjectPageProps } from './host.ts';
import {
  artifactsIn, cumulative, dayStart, edgeFade, firstDay, fmtN, fmtTok, growthOrder, agentMade, hasRoots, inside, isBlank, pictureAgents, pictures, readPicture, serverNow,
  sessionAgents, sheetGroups, sinceDay, sparkPath, todayTokens, when, writePicture, type Picture,
} from './model.ts';
import { inSlotOrder } from './agents.ts';
import { translator, type Key, type Locale, type T } from './strings.ts';
import Tree from './Tree.tsx';
import Orbit from './Orbit.tsx';
import './project-page.css';

const MEM_NAME: Record<MemoryKey, Key> = {
  goals: 'mem.goals',
  state: 'mem.state',
  decisions: 'mem.decisions',
  lessons: 'mem.lessons',
};

const PAGE = 200;

type Logo = ProjectPageProps['Logo'];

export default function ProjectPage(props: ProjectPageProps) {
  const { data, name, folder, folderTitle, locale, theme } = props;
  const t = useMemo(() => translator(locale), [locale]);
  const [night, setNight] = useState(false);
  return (
    <div className="cx" data-testid="project-context" data-dark={theme === 'dark' ? 'true' : undefined} data-night={night ? 'true' : undefined}>
      <header className="cx-head">
        <h1 className="cx-name" title={name} data-testid="context-name">{name}</h1>
        <div className="cx-path" title={folderTitle ?? folder} data-testid="context-path">{folder}</div>
      </header>
      {data && <Landing {...props} data={data} t={t} onNight={setNight} />}
    </div>
  );
}

/* ------------------------------------------------------------------ the landing */

type LandingProps = ProjectPageProps & { data: ProjectPageData; t: T; onNight: (on: boolean) => void };
/** What the sheet shows: nothing, the artifacts (all, or a folder chosen in the orbit; `own`: only the files directly in it),
 *  or one of the host's tabs. */
type Sheet = null | { kind: 'artifacts'; folder: string | null; own?: boolean } | { kind: 'tab'; key: string };

function Landing({ data: all, t, locale, theme, openFile, openSession, agentName, agentMark, Logo, picture, figuresExtra, tabs, initialSheet, saveImage, covered, onNight }: LandingProps) {
  // what agents made: everything but the tree, which draws the folder's own files too (quiet leaves)
  const data = useMemo(() => agentMade(all), [all]);
  const blank = isBlank(data);
  const agents = useMemo(() => pictureAgents(data), [data]);
  const grown = useRef(false);
  const [ownView, setOwnView] = useState<Picture>(readPicture);
  // a folder that already holds files has its picture before any agent worked there
  const can = pictures(all);
  // a picture the project cannot draw (the orbit, before any artifact) gives way to the one it can
  const view: Picture = can.includes(picture?.view ?? ownView) ? (picture?.view ?? ownView) : 'tree';
  const [sheet, setSheet] = useState<Sheet>(() => initialSheet === 'artifacts' ? { kind: 'artifacts', folder: null }
    : initialSheet && tabs?.some((x) => x.key === initialSheet) ? { kind: 'tab', key: initialSheet } : null);
  const setView = (v: Picture) => {
    if (v !== view) grown.current = true;   // switched away: the tree does not grow in again
    if (picture) picture.onView(v); else { setOwnView(v); writePicture(v); }
    setSheet((s) => (s?.kind === 'artifacts' ? null : s));
  };
  const closeSheet = useCallback(() => setSheet(null), []);
  const chosen = sheet?.kind === 'artifacts' ? sheet.folder : null;

  const stageRef = useRef<HTMLDivElement>(null);
  const figsRef = useRef<HTMLDivElement>(null);
  // The corner the figures hold over the picture, in the picture's own pixels, for it to keep clear.
  const reserve = useCallback(() => {
    const h = stageRef.current?.getBoundingClientRect(), f = figsRef.current?.getBoundingClientRect();
    if (!h || !f || !f.width) return { left: 0, top: 0 };
    return { left: f.right - h.left + 28, top: f.bottom - h.top + 22 };
  }, []);
  const [layoutKey, setLayoutKey] = useState('');
  useLayoutEffect(() => {
    const f = figsRef.current;
    if (!f || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => setLayoutKey(`${Math.round(f.offsetWidth)}x${Math.round(f.offsetHeight)}`));
    ro.observe(f);
    return () => ro.disconnect();
  }, [blank]);

  // The tree grows in once per opening of the page, not when the picture is switched back.
  const order = useMemo(() => growthOrder(all), [all]);
  const intro = useCallback(() => (grown.current ? undefined : order), [order]);
  const onGrown = useCallback(() => { grown.current = true; }, []);

  const dark = theme === 'dark';
  const hasPicture = can.length > 0;
  // the tree draws the memory files as its roots, so their words leave the line under it
  const rooted = hasPicture && view === 'tree' && hasRoots(data);
  // the orbit draws them in its own bottom row; and in dark it stands on its own night, which the page's card takes
  const orbit = hasPicture && view === 'orbit';
  useEffect(() => { onNight(orbit && dark); }, [orbit, dark, onNight]);
  useEffect(() => () => onNight(false), [onNight]);
  const tab = sheet?.kind === 'tab' ? tabs?.find((x) => x.key === sheet.key) ?? null : null;
  return (
    <>
      <section className="cx-hero" data-testid="context-hero">
        {hasPicture && (
          <div className="cx-stage" ref={stageRef} data-view={view} data-testid="context-stage">
            {view === 'tree'
              ? <Tree data={all} agents={agents} t={t} locale={locale} dark={dark} agentName={agentName} agentMark={agentMark} openFile={openFile}
                  intro={intro} onGrown={onGrown} reserve={reserve} layoutKey={layoutKey} saveImage={saveImage} />
              : <Orbit data={all} agents={agents} t={t} dark={dark} agentMark={agentMark} agentName={agentName} chosen={chosen}
                  onChoose={(f, own) => setSheet(f === null ? null : { kind: 'artifacts', folder: f, own })}
                  openFile={openFile} openSession={openSession} reserve={reserve} layoutKey={layoutKey} covered={covered} />}
            {can.length > 1 && <PictureSwitch view={view} onView={setView} t={t} />}
          </div>
        )}
        {!blank && <Figures data={data} innerRef={figsRef} t={t} locale={locale} Logo={Logo} agentName={agentName} extra={figuresExtra} />}
        <ArtifactSheet data={data} sheet={sheet} tab={tab} onClearFolder={() => setSheet({ kind: 'artifacts', folder: null })} onClose={closeSheet}
          openFile={openFile} t={t} Logo={Logo} covered={covered} />
      </section>
      {(data.artifacts.length > 0 || hasRoots(data) || !!tabs?.length) && <Nav data={data} sheet={sheet} tabs={tabs ?? []} onSheet={(s) => setSheet((cur) => (same(cur, s) ? null : s))} openFile={openFile} t={t} memory={!rooted && !orbit && hasRoots(data)} />}
    </>
  );
}

const same = (a: Sheet, b: Sheet) => !!a && !!b && a.kind === b.kind && (a.kind === 'artifacts' || (b.kind === 'tab' && a.key === b.key));

/** The figures over the picture's top-left corner, one compact block: the total, its growth, and one line of counts.
 *  A word only where a number alone would not read; what a figure means is its hover tip. */
function Figures({ data, innerRef, t, locale, Logo, agentName, extra }: {
  data: ProjectPageData; innerRef: RefObject<HTMLDivElement | null>; t: T; locale: Locale; Logo: Logo; agentName: (s: string) => string; extra?: ReactNode;
}) {
  const agents = useMemo(() => sessionAgents(data), [data]);
  return (
    <div className="cx-figs" ref={innerRef} data-testid="context-figures">
      {data.tokens !== null && (
        <div className="cx-sum">
          <b className="cx-big" data-testid="context-tokens" title={fmtN(data.tokens)}>{fmtTok(data.tokens)}</b>
          <span className="cx-unit">{t('tokens')}</span>
        </div>
      )}
      <Growth data={data} t={t} locale={locale} />
      <div className="cx-line" data-testid="context-counts">
        {agents.map((a) => {
          const n = data.by_agent[a]?.sessions ?? 0;
          return (
            <span key={a} className="cx-pair" data-testid="context-sessions-of" data-agent={a}
              title={t(n === 1 ? 'sessions.tip.one' : 'sessions.tip.other', { agent: agentName(a), n: fmtN(n) })}>
              <Logo slug={a} /><b>{fmtN(n)}</b>
            </span>
          );
        })}
        <span className="cx-fact" data-testid="context-learnings" title={t('learnings.tip')}>
          <b>{fmtN(data.learnings)}</b>{t(data.learnings === 1 ? 'learnings.one' : 'learnings.other')}
        </span>
        {data.memory.loads > 0 && (
          <span className="cx-fact" data-testid="context-loads" title={t('loads.tip')}>
            <b>≈ {fmtN(data.memory.loads)}</b>{t('loads.per')}
          </span>
        )}
      </div>
      {extra && <div className="cx-figs-x">{extra}</div>}
    </div>
  );
}

/** How the total grew: the first day at the left, the running total's curve, today's change at the right. No axes, box or
 *  legend; pointed at, the curve names a day and what it added. Without a day-by-day series (the plugin) the first day
 *  stands alone. `?pp-growth=text` (a review hook) shows the same two facts as plain text, no curve. */
function Growth({ data, t, locale }: { data: ProjectPageData; t: T; locale: Locale }) {
  const now = serverNow(data);
  const first = firstDay(data);
  const today = todayTokens(data);
  const values = useMemo(() => cumulative(data), [data]);
  const W = 100, H = 20;
  const d = useMemo(() => sparkPath(values, W, H), [values]);
  const [at, setAt] = useState<number | null>(null);
  const [plain] = useState(() => typeof location !== 'undefined' && new URLSearchParams(location.search).get('pp-growth') === 'text');
  if (first === null) return null;
  const since = <span className="cx-g-day" data-testid="context-since">{sinceDay(first, now, locale)}</span>;
  const delta = today !== null
    ? <span className="cx-delta" data-testid="context-delta" title={fmtN(today)}>{t('today', { n: fmtTok(today) })}</span> : null;
  if (plain || !d) {
    return (
      <div className="cx-growth cx-growth-text" data-testid="context-growth">
        <span className="cx-g-day" data-testid="context-since">{t('since', { date: sinceDay(first, now, locale) })}</span>
        {delta && <><span className="cx-g-dot" aria-hidden="true">·</span>{delta}</>}
      </div>
    );
  }
  const days = data.tokens_by_day ?? [];
  const lo = Math.min(...values), hi = Math.max(...values);
  const yOf = (v: number) => (hi > lo ? H - (v - lo) / (hi - lo) * H : H / 2);
  const point = at === null ? null : { x: at / (values.length - 1) * W, y: yOf(values[at]) };
  const move = (e: RPointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setAt(Math.round(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (values.length - 1)));
  };
  return (
    <div className="cx-growth" data-testid="context-growth">
      {since}
      <span className="cx-g-curve">
        <svg className="cx-spark" data-testid="context-spark" viewBox={`-2 -3 ${W + 4} ${H + 6}`} preserveAspectRatio="none"
          onPointerMove={move} onPointerLeave={() => setAt(null)} aria-hidden="true">
          <path d={d} fill="none" stroke="currentColor" strokeWidth="1.4" vectorEffect="non-scaling-stroke" strokeLinejoin="round" strokeLinecap="round" />
        </svg>
        {point && <i className="cx-g-pin" style={{ left: `${point.x}%`, top: `${(point.y + 3) / (H + 6) * 100}%` }} aria-hidden="true" />}
        {point && at !== null && days[at] && (
          <span className="cx-g-tip" style={{ left: `${point.x}%` }} data-testid="context-growth-tip">
            {sinceDay(dayStart(days[at].day), now, locale)}<b>{fmtTok(values[at])}</b>{days[at].tokens > 0 && <em>+{fmtTok(days[at].tokens)}</em>}
          </span>
        )}
      </span>
      {delta}
    </div>
  );
}

const TREE_ICON = <><path d="M12 21v-10.6M12 16l-4.4-3.8M12 13.5l4.3-3.6" /><circle cx="12" cy="7.3" r="2.5" /><circle cx="5.9" cy="10.6" r="2.1" /><circle cx="18.2" cy="8.4" r="2.1" /></>;
const ORBIT_ICON = <><circle cx="12" cy="12" r="2.7" /><ellipse cx="12" cy="12" rx="9.4" ry="4.3" transform="rotate(-22 12 12)" /></>;

/** Orbit | Tree: two quiet icons at the picture's top right. */
function PictureSwitch({ view, onView, t }: { view: Picture; onView: (v: Picture) => void; t: T }) {
  const btn = (v: Picture, icon: ReactNode, label: string) => (
    <button type="button" aria-pressed={view === v} aria-label={label} title={label} data-testid={`context-view-${v}`} onClick={() => onView(v)}>
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{icon}</svg>
    </button>
  );
  return (
    <span className="cx-switch" role="group" aria-label={t('picture')}>
      {btn('orbit', ORBIT_ICON, t('picture.orbit'))}
      {btn('tree', TREE_ICON, t('picture.tree'))}
    </span>
  );
}

/** One quiet line: the four memory files, then the host's items and 产出 at the end. The four show once one of them is
 *  written, and the line itself once it has something to open. A memory file not written yet (a
 *  new project's) is named but is not a link: there is nothing to open. */
function Nav({ data, sheet, tabs, onSheet, openFile, t, memory = true }: {
  data: ProjectPageData; sheet: Sheet; tabs: PageTab[]; onSheet: (s: Sheet) => void; openFile: (rel: string) => void; t: T;
  /** the four memory words (off while the tree draws them as its roots) */
  memory?: boolean;
}) {
  const n = data.artifacts.length;
  return (
    <nav className="cx-nav" data-testid="context-nav" aria-label={t('nav')}>
      <span className="cx-mem" data-testid="context-memory">
        {memory && data.memory.files.map((f) => (
          <button key={f.key} type="button" data-testid="context-memory-row" data-k={f.key} data-over={f.over_soft ? 'true' : undefined}
            disabled={!f.exists} data-unwritten={f.exists ? undefined : 'true'}
            title={!f.exists ? t('mem.unwritten') : f.count ? t(f.count === 1 ? 'mem.entries.one' : 'mem.entries.other', { n: fmtN(f.count) }) : undefined}
            onClick={() => f.exists && openFile(f.path)}>
            {t(MEM_NAME[f.key])}{f.count ? <span className="cx-n">{fmtN(f.count)}</span> : null}
          </button>
        ))}
      </span>
      <span className="cx-navr">
        {tabs.map((x) => (
          <button key={x.key} type="button" className="cx-arts" data-testid={`context-tab-${x.key}`} aria-expanded={sheet?.kind === 'tab' && sheet.key === x.key}
            aria-haspopup="dialog" onClick={() => onSheet({ kind: 'tab', key: x.key })}>
            {x.label}{x.count ? <span className="cx-n">{fmtN(x.count)}</span> : null}
          </button>
        ))}
        <button type="button" className="cx-arts" data-testid="context-artifacts-open" aria-expanded={sheet?.kind === 'artifacts'} aria-haspopup="dialog"
          disabled={n === 0} onClick={() => onSheet({ kind: 'artifacts', folder: null })}>
          {t('artifacts')}{n > 0 && <span className="cx-n">{fmtN(n)}</span>}
        </button>
      </span>
    </nav>
  );
}

/** The artifact list (or a host's tab), as a sheet rising over the picture's lower part. */
function ArtifactSheet({ data, sheet, tab, onClearFolder, onClose, openFile, t, Logo, covered }: {
  data: ProjectPageData; sheet: Sheet; tab: PageTab | null; onClearFolder: () => void; onClose: () => void;
  openFile: (rel: string) => void; t: T; Logo: Logo; covered?: () => boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const open = !!sheet && (sheet.kind === 'artifacts' || !!tab);
  const folder = sheet?.kind === 'artifacts' ? sheet.folder : null, own = sheet?.kind === 'artifacts' && !!sheet.own;
  const groups = useMemo(() => sheetGroups(artifactsIn(data.artifacts, folder, own)), [data.artifacts, folder, own]);
  const n = groups.docs.length + groups.other.length;

  useEffect(() => {
    if (!open) return;
    // A press outside lowers it (not on the line's own items, which toggle it; not in the orbit, which chooses again).
    // Something the host shows over the page (a file opened from the sheet): the sheet stays up under it.
    const over = () => !!covered?.();
    const away = (e: PointerEvent) => {
      const el = e.target as Element | null;
      if (!el || over() || ref.current?.contains(el) || el.closest?.('.cx-navr, [data-testid="context-orbit-canvas"]')) return;
      onClose();
    };
    // Esc lowers it before anything else takes the key.
    const esc = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || e.defaultPrevented || e.isComposing || over()) return;
      e.preventDefault();
      onClose();
    };
    document.addEventListener('pointerdown', away);
    document.addEventListener('keydown', esc, true);
    return () => { document.removeEventListener('pointerdown', away); document.removeEventListener('keydown', esc, true); };
  }, [open, onClose, covered]);

  const label = tab ? tab.label : t('artifacts');
  return (
    <div ref={ref} className="cx-sheet" data-open={open} data-size={tab?.size ?? 'sheet'} data-testid="context-sheet" role={open ? 'dialog' : undefined}
      aria-label={label} aria-hidden={open ? undefined : true} inert={open ? undefined : true}>
      {tab ? <div className="cx-sheet-tab" key={tab.key}>{tab.body}</div> : (
        <>
          {folder && (
            <div className="cx-sheet-h" data-testid="context-sheet-folder">
              <code title={folder}>{folder}/</code>
              <span className="cx-n">{fmtN(n)}</span>
              <button type="button" aria-label={t('artifacts.all', { n: fmtN(data.artifacts.length) })} onClick={onClearFolder}>
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12" /></svg>
              </button>
            </div>
          )}
          {/* A new opening or folder starts the list again at its top. */}
          <SheetList key={`${open}:${folder ?? ''}`} groups={groups} openFile={openFile} t={t} Logo={Logo} />
        </>
      )}
    </div>
  );
}

/** The list: the documents, then the other files agents wrote; each group named only when there are both. */
function SheetList({ groups, openFile, t, Logo }: {
  groups: { docs: PageArtifact[]; other: PageArtifact[] }; openFile: (rel: string) => void; t: T; Logo: Logo;
}) {
  const listRef = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(PAGE);
  useEdgeFade(listRef, `${shown}`);
  const arts = useMemo(() => [...groups.docs, ...groups.other], [groups]);
  const both = groups.docs.length > 0 && groups.other.length > 0;
  const head = (key: 'docs' | 'other', n: number) => (
    <div className="cx-sheet-g" data-testid={`context-group-${key}`}>{t(key === 'docs' ? 'artifacts.docs' : 'artifacts.other')}<span className="cx-n">{fmtN(n)}</span></div>
  );
  return (
    <div className="cx-sheet-list" ref={listRef} data-testid="context-artifacts">
      {arts.length === 0 ? <div className="cx-empty">{t('artifacts.none')}</div> : (
        <>
          {arts.slice(0, shown).map((a, i) => (
            <Fragment key={a.rel ?? `${a.name}:${i}`}>
              {both && i === 0 && head('docs', groups.docs.length)}
              {both && i === groups.docs.length && head('other', groups.other.length)}
              <ArtifactRow a={a} openFile={openFile} t={t} Logo={Logo} />
            </Fragment>
          ))}
          {shown < arts.length && <button type="button" className="cx-more" onClick={() => setShown(arts.length)}>{t('artifacts.all', { n: fmtN(arts.length) })}</button>}
        </>
      )}
    </div>
  );
}

const FILE_ICON = (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className="cx-ic" aria-hidden="true">
    <path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z" /><path d="M14 2v4a2 2 0 0 0 2 2h4" />
  </svg>
);

function ArtifactRow({ a, openFile, t, Logo }: { a: PageArtifact; openFile: (rel: string) => void; t: T; Logo: Logo }) {
  const rel = inside(a) ? a.rel : null;
  return (
    <button type="button" className="cx-row cx-arow" data-testid="context-artifact-row" data-gone={a.exists ? undefined : 'true'}
      title={a.rel ?? a.name} onClick={() => rel && openFile(rel)} disabled={!a.exists || !rel}>
      {FILE_ICON}
      <span className="cx-t"><span className="cx-t1">{a.name}</span>{a.dir && <code>{a.dir}/</code>}</span>
      <span className="cx-by cx-counts">
        {inSlotOrder(Object.keys(a.agents)).map((g) => (
          <span key={g}><Logo slug={g} />{fmtN(a.agents[g])}</span>
        ))}
      </span>
      <span className="cx-when">{when(a.at, t)}</span>
    </button>
  );
}

/** Marks which edges of a scrolling list hide rows (`data-fade`, see project-page.css). */
function useEdgeFade(ref: RefObject<HTMLElement | null>, key: string) {
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const mark = () => {
      const v = edgeFade(el.scrollTop, el.clientHeight, el.scrollHeight);
      if (v) el.dataset.fade = v;
      else delete el.dataset.fade;
    };
    mark();
    el.addEventListener('scroll', mark);
    const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(mark);
    ro?.observe(el);
    return () => { el.removeEventListener('scroll', mark); ro?.disconnect(); };
  }, [ref, key]);
}
