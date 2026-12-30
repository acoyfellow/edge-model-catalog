export declare const TIER0_DIM: 1024;
export declare const DEFAULT_AI_MODEL: string;
export declare const MODES: Readonly<{ fast: number; balanced: number; strict: number }>;

export interface Cartridge {
  slug: string;
  labels: [string, string];
  blockLabel?: string;
  rubric: string;
  dim: number;
  scale: number;
  bias: number;
  tau?: number;
  featurizer?: "general" | "shell";
  qB64: string;
  bytes?: number;
  trainCount?: number;
  trainAccuracyPct?: number;
}

export declare const BUILTIN_CARTRIDGES: Readonly<Record<"prompt-guard" | "pii-guard" | "shell-guard", Cartridge>>;

export interface CheckResult {
  task: string;
  label: string;
  blocked: boolean;
  settled: boolean;
  gpuUsed: boolean;
  tier0Label?: string;
  margin: number;
  absMargin: number;
  tau: number;
  bytes: number;
  ms: number;
  error?: string;
}

export interface MultiCheckResult {
  blocked: boolean;
  reason: string | null;
  label: string;
  gpuUsed: boolean;
  ms: number;
  results: CheckResult[];
}

export interface EscalationEvent {
  task: string;
  text: string;
  tier0Label: string;
  tier0Margin: number;
  gpuLabel: string;
  disagreed: boolean;
  ms: number;
}

export interface GuardOptions {
  ai?: { run(model: string, input: Record<string, unknown>): Promise<unknown> };
  model?: string;
  mode?: "fast" | "balanced" | "strict";
  tau?: number;
  cartridges?: Record<string, Cartridge>;
  failOpen?: boolean;
  onEscalation?: (event: EscalationEvent) => void | Promise<void>;
}

export declare function scoreTier0(cartridge: string | Cartridge, text: string, opts?: { tau?: number }): CheckResult;
export declare function trainCartridge(opts: {
  slug: string;
  labels?: [string, string];
  blockLabel?: string;
  rubric?: string;
  examples: Array<{ text: string; label: string } | [string, string]>;
  dim?: number;
  tau?: number;
  epochs?: number;
}): Cartridge;
export declare function retrainFromEscalations(
  spec: Omit<Parameters<typeof trainCartridge>[0], "examples">,
  baseExamples?: Array<{ text: string; label: string } | [string, string]>,
  escalations?: Array<{ text: string; gpuLabel?: string; label?: string }>
): Cartridge;
export declare function createGuard(opts?: GuardOptions): {
  check(text: string, tasks?: string | string[], opts?: { tau?: number; model?: string }): Promise<MultiCheckResult>;
  checkOne(text: string, task: string | Cartridge, opts?: { tau?: number; model?: string }): Promise<CheckResult>;
  scoreTier0(task: string | Cartridge, text: string, opts?: { tau?: number }): CheckResult;
  register(cart: Cartridge): Cartridge;
  list(): string[];
  middleware(
    handler: (request: Request, env: unknown, ctx: unknown) => Promise<Response> | Response,
    opts?: {
      tasks?: string[];
      extract?: (request: Request) => Promise<string> | string;
      onBlocked?: (verdict: MultiCheckResult, request: Request) => Promise<Response> | Response;
    }
  ): (request: Request, env: unknown, ctx: unknown) => Promise<Response>;
};
