import type { AgentProgram } from './projects';

const ONE_SECTION_MINUTES = 9.35;
const SECTIONS_POWER = 0.43;
const AGENTS_POWER = 0.18;
const SPREAD = { low: 0.6, high: 1.69 };

const FAMILIES: [RegExp, number][] = [
  [/opus/i, 1],
  [/fable/i, 2.11],
  [/sonnet/i, 2.48],
  [/astra/i, 0.41],
  [/sol/i, 0.5],
];

const EFFORTS: Record<string, number> = {
  none: 0.3, low: 0.3, medium: 0.53, high: 1, xhigh: 2.04, max: 2.75, ultra: 2.75, persistent: 2.75,
};

const NAMED_EFFORT = /-(low|medium|high|xhigh)$/;

export type Estimate = { minutes: number; low: number; high: number; rough: boolean };

function family(model: string, program: AgentProgram | undefined) {
  const name = model || (program === 'claude-code' || !program ? 'opus' : '');
  const found = FAMILIES.find(([pattern]) => pattern.test(name));
  return found ? { factor: found[1], rough: false } : { factor: 1, rough: true };
}

function effortFactor(model: string, effort: string) {
  const named = NAMED_EFFORT.exec(model)?.[1];
  return EFFORTS[effort || named || 'high'] ?? 1;
}

export function estimate(model: string, effort: string, sections: number, agents: number, program?: AgentProgram): Estimate {
  const { factor, rough } = family(model, program);
  const minutes = ONE_SECTION_MINUTES * factor * effortFactor(model, effort)
    * Math.max(sections, 1) ** SECTIONS_POWER * Math.max(agents, 1) ** AGENTS_POWER;
  return { minutes: roundTime(minutes), low: roundTime(minutes * SPREAD.low), high: roundTime(minutes * SPREAD.high), rough };
}

function roundTime(minutes: number) {
  const step = minutes < 30 ? 5 : minutes < 120 ? 10 : minutes < 360 ? 15 : 30;
  return Math.max(5, Math.round(minutes / step) * step);
}

export function formatTime(minutes: number) {
  const hours = Math.floor(minutes / 60);
  const rest = Math.round(minutes - hours * 60);
  if (!hours) return `${rest} min`;
  return rest ? `${hours} h ${rest} min` : `${hours} h`;
}
