// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Settings → Voice input: the two models on this computer. Choose the one
 * the mic uses, download the other, delete one. Nothing here until the
 * daemon answers; nothing at all on a daemon without voice.
 */

import VoiceModelList from './VoiceModelList';
import { useVoice } from '../voice/voiceStore';

export default function VoiceSettings() {
  const voice = useVoice();
  if (!voice || !voice.available) return null;
  return (
    <div data-testid="voice-settings">
      <VoiceModelList snapshot={voice} variant="settings" />
    </div>
  );
}
