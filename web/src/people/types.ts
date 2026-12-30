// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Spec 226 — the shapes of the People routes (§3.7), as the daemon sends them. */

/** `disconnected`: they removed me; the row is mine to remove. */
export type ContactState = 'connected' | 'incoming' | 'outgoing' | 'disconnected';

export interface ContactSwitches {
  answer_without_me: boolean;
  start_without_me: boolean;
  deliver_without_me: boolean;
  send_without_confirm: boolean;
}

export interface Contact {
  id: string;
  name: string;
  /** What they do, in their own words; an older daemon does not send it. */
  does?: string;
  state: ContactState;
  added_at: string;
  /** Project ids this person's requests may reach. */
  projects: string[];
  fixed_project: string | null;
  switches: ContactSwitches;
  open: { from_me: number; to_me: number };
}

export interface PeopleMe {
  name: string;
  /** What I do, in my own words. */
  does?: string;
  /** false: other people's computers need to reach this one and cannot. */
  reachable: boolean;
  /** Why not: a reason of `phone/anywhere.ts`. */
  reason?: string | null;
}

export interface PeopleAnswer {
  me: PeopleMe;
  contacts: Contact[];
}

export interface Invite {
  line: string;
  /** null when no rendezvous is reachable. */
  code: string | null;
  /** The line's; the code has a shorter one of its own. */
  expires_at: string;
  code_expires_at: string | null;
}

export type RequestState =
  | 'sent' | 'aligning' | 'agreed' | 'in_progress' | 'ready' | 'delivered'
  /** `answered`: a question that needed no work, finished. */
  | 'waiting' | 'declined' | 'closed' | 'answered';

export interface RequestPoint {
  who: 'me' | 'them';
  text: string;
}

export interface PersonRequest {
  id: string;
  contact_id: string;
  contact_name: string;
  direction: 'out' | 'in';
  title: string;
  state: RequestState;
  waiting_on: Array<'me' | 'them'>;
  outcome_md: string | null;
  points: RequestPoint[];
  due: string | null;
  due_soon: boolean;
  late: boolean;
  /** null = not placed in a project yet. */
  project_id: string | null;
  session_id: string | null;
  origin_session_id: string | null;
  exchanges: number;
  /** The buttons that apply now, from the daemon's own rules. */
  actions: Array<RequestAction | 'place'>;
  /** Nothing runs until I say so; `accept` then means "go on". */
  held: boolean;
  /** Its chat can change nothing (before Start; always for the sender). */
  read_only?: boolean;
  created_at: string;
  updated_at: string;
}

/** One message of the exchange (only `GET /people/requests/{id}` has them). */
export interface RequestMessage {
  id: string;
  side: 'me' | 'them';
  by: 'agent' | 'person';
  kind: string;
  text: string;
  files: string[];
  at: string;
}

export type RequestAction = 'accept' | 'start' | 'decline' | 'deliver' | 'close';

/** The mark a request session carries in the session list. */
export interface PersonRequestMark {
  request_id: string;
  contact_id: string;
  contact_name: string;
}
