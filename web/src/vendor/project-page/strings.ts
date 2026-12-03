// SPDX-License-Identifier: GPL-3.0-or-later
//
// The project page's words, its own catalog: Chinese is the source of truth,
// the English is derived from it. A host passes only the locale; a missing
// zh falls back to en, a missing key shows the key. Plurals are two keys
// (.one / .other) chosen in code; counts are baked into the string as {n}.

export type Locale = 'zh' | 'en';
export type Vars = Record<string, string | number>;

export const STRINGS = {
  'artifacts': { zh: '产出', en: 'Artifacts' },
  'artifacts.none': { zh: '没有产出', en: 'No artifacts' },
  'artifacts.all': { zh: '全部 · {n}', en: 'Show all · {n}' },
  'artifacts.docs': { zh: '文档', en: 'Documents' },
  'artifacts.other': { zh: '其他文件', en: 'Other files' },
  'learnings.one': { zh: '经验', en: 'learning' },
  'learnings.other': { zh: '经验', en: 'learnings' },
  'learnings.tip': { zh: '决策与经验的条目', en: 'Decisions and lessons recorded' },
  'loads.per': { zh: '/会话', en: '/session' },
  'loads.tip': { zh: '任意 Agent 的新会话从这个项目读取的量。估算：字符数 ÷ 4', en: 'What a new session of any agent loads from this project. Estimate: characters ÷ 4' },
  'mem.decisions': { zh: '决策', en: 'Decisions' },
  'mem.entries.one': { zh: '{n} 条', en: '{n} entry' },
  'mem.entries.other': { zh: '{n} 条', en: '{n} entries' },
  'mem.goals': { zh: '目标', en: 'Goals' },
  'mem.lessons': { zh: '经验', en: 'Lessons' },
  'mem.state': { zh: '现状', en: 'Now' },
  'mem.unwritten': { zh: '还没有写入', en: 'Not written yet' },
  'nav': { zh: '记忆与产出', en: 'Memory and artifacts' },
  'orbit.edits.one': { zh: '{n} 次编辑', en: '{n} edit' },
  'orbit.edits.other': { zh: '{n} 次编辑', en: '{n} edits' },
  'galaxy.agents.one': { zh: '{n} 个 Agent', en: '{n} agent' },
  'galaxy.agents.other': { zh: '{n} 个 Agent', en: '{n} agents' },
  'galaxy.entry': { zh: '{file} · 第 {i} 条，共 {n} 条', en: '{file} · entry {i} of {n}' },
  'galaxy.folders.one': { zh: '{n} 个文件夹', en: '{n} folder' },
  'galaxy.folders.other': { zh: '{n} 个文件夹', en: '{n} folders' },
  'galaxy.here.none': { zh: '没有写这里的文件', en: 'no files here' },
  'galaxy.here.one': { zh: '写了这里 {n} 个文件', en: '{n} file here' },
  'galaxy.here.other': { zh: '写了这里 {n} 个文件', en: '{n} files here' },
  'galaxy.label': { zh: '{name}的星图：{files}，{folders}，{agents}', en: '{name} as a galaxy: {files}, {folders}, {agents}' },
  'galaxy.session': { zh: '会话', en: 'Session' },
  'galaxy.tokens': { zh: '{n} token', en: '{n} tokens' },
  'orbit.recent': { zh: '近 7 天 +{n}', en: '+{n} in 7 days' },
  'picture': { zh: '视图', en: 'View' },
  'picture.orbit': { zh: '轨道', en: 'Orbit' },
  'picture.tree': { zh: '树', en: 'Tree' },
  'save': { zh: '保存图片', en: 'Save image' },
  'save.names': { zh: '名称', en: 'Names' },
  'save.square': { zh: '保存方图', en: 'Save square image' },
  'save.wide': { zh: '保存横图', en: 'Save wide image' },
  'sessions.other': { zh: '会话', en: 'sessions' },
  'sessions.tip.one': { zh: '{agent} · {n} 个会话', en: '{agent} · {n} session' },
  'sessions.tip.other': { zh: '{agent} · {n} 个会话', en: '{agent} · {n} sessions' },
  'since': { zh: '{date}以来', en: 'Since {date}' },
  'today': { zh: '+{n} 今天', en: '+{n} today' },
  'tokens': { zh: 'token', en: 'tokens' },
  'tree.files.one': { zh: '{n} 个文件', en: '{n} file' },
  'tree.files.other': { zh: '{n} 个文件', en: '{n} files' },
  'tree.files.word': { zh: '个文件', en: 'files' },
  'tree.label': { zh: 'Agent 写过的文件夹', en: "The project's folders as its agents wrote in them" },
  'tree.open': { zh: '打开', en: 'Open' },
  'tree.sessions.one': { zh: '{n} 个会话', en: '{n} session' },
  'tree.sessions.other': { zh: '{n} 个会话', en: '{n} sessions' },
  'when.days': { zh: '{n} 天前', en: '{n}d ago' },
  'when.hours': { zh: '{n} 小时前', en: '{n}h ago' },
  'when.minutes': { zh: '{n} 分钟前', en: '{n}m ago' },
  'when.seconds': { zh: '{n} 秒前', en: '{n}s ago' },
} satisfies Record<string, { zh?: string; en: string }>;

export type Key = keyof typeof STRINGS;
export type T = (key: Key, vars?: Vars) => string;

export function translate(locale: Locale, key: Key, vars?: Vars): string {
  const e = (STRINGS as Record<string, { zh?: string; en: string }>)[key];
  const s = e ? (locale === 'zh' ? e.zh ?? e.en : e.en) : key;
  return vars ? s.replace(/\{(\w+)\}/g, (m, k: string) => (k in vars ? String(vars[k]) : m)) : s;
}

/** The translator for a locale (bind it once per locale, not per render). */
export const translator = (locale: Locale): T => (key, vars) => translate(locale, key, vars);
