import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from "@ai-sdk/provider"
import type { Plugin } from "@opencode/plugin/effect"
import { Effect } from "effect"
import {
  AcpProcess,
  AgyNotFoundError,
  FALLBACK_MODELS,
  buildModelCatalog,
  discoverAcpModels,
  hasLiveModelCatalog,
  isStructuredQuotaError,
  resolveAcpModelTarget,
  type AcpDiscoveredModel,
  type AcpElicitationRequestParams,
  type AcpElicitationResponse,
  type AcpPermissionOutcome,
  type AcpPermissionRequestParams,
  type AcpProcessOptions,
  type AcpPromptResult,
  type AcpSessionUpdate,
} from "./acp-client.js"
import {
  accountArgs,
  accountEnv,
  loadAccountsConfig,
  splitAccountModelId,
  type AcpAccount,
  type AcpAccountsConfig,
} from "./accounts.js"
import { adaptOcResponseForAgy, isHiddenFromAgy, summarizeCodeModeCatalog } from "./agy-tools.js"
import { logNativeTool } from "./debug-tools-log.js"
import {
  ACP_PROVIDER_ID,
  API_ERROR_ABORT_PATTERN,
  buildTextOnlyHandoffPromptBlocks,
  buildThinAcpPromptBlocks,
  extractToolResultsFromPrompt,
  hasUnseenNonAcpAssistantHistory,
  isSyntheticRestartAfterError,
} from "./history-sanitizer.js"
import { McpRelayServer, type McpCallToolResult, type McpToolDescriptor } from "./mcp-relay.js"
import { mapNativeTool } from "./native-tool-map.js"
import { readAcpPreamble } from "./preamble.js"
import {
  elicitationToQuestions,
  parseQuestionToolAnswers,
  type OpenCodeQuestion,
} from "./question-bridge.js"

/** OpenCode's built-in tool that asks the user questions. */
const OPENCODE_QUESTION_TOOL = "question"

export type AcpMode = "auto" | "accept-edits" | "default" | "plan"

class PluginDisposedError extends Error {
  constructor() {
    super("Antigravity ACP plugin instance was disposed")
    this.name = "PluginDisposedError"
  }
}

/**
 * Thrown when an in-flight `ensureAcpSession` start is invalidated by a
 * concurrent `setCodeMode()` / `resetSession()` (mode flip or generation bump).
 * The stale proc is disposed without being installed; the caller retries once
 * with the current mode.
 */
class StaleAcpStartError extends Error {
  constructor() {
    super("ACP session start superseded by a mode change; retrying")
    this.name = "StaleAcpStartError"
  }
}

const NATIVE_SHADOWED_TOOLS = new Set([
  "read",
  "write",
  "edit",
  "multiedit",
  "apply_patch",
  "bash",
  "shell",
  "grep",
  "glob",
  "ls",
  "list",
  // agy's own ask_question is bridged to this tool, so don't offer it twice.
  OPENCODE_QUESTION_TOOL,
])

/** Left out of the gateway's tool list: agy has its own (or bridges them, like ask_question). */
const GATEWAY_EXCLUDED_TOOLS = [...NATIVE_SHADOWED_TOOLS]

/**
 * The OpenCode tool and arguments of an agy call to the `oc` server, shown as
 * `oc_<tool>` when OpenCode runs it directly (agy names it `mcp_oc_<tool>`, or
 * wraps it in `call_mcp_tool` when it loads client MCP servers lazily).
 */
export function ocGatewayCall(name: string, rawInput: unknown): { readonly tool: string; readonly input: unknown } | undefined {
  if (!isOcRelayToolCall(name, rawInput)) return undefined
  if (name.startsWith("mcp_oc_")) return { tool: name.slice("mcp_oc_".length), input: rawInput ?? {} }
  const wrapper = rawInput && typeof rawInput === "object" ? (rawInput as Record<string, unknown>) : {}
  const tool = wrapper.ToolName ?? wrapper.toolName ?? wrapper.tool_name ?? wrapper.name ?? wrapper.tool
  let input = wrapper.Arguments ?? wrapper.arguments ?? wrapper.args ?? wrapper.input ?? {}
  if (typeof input === "string") {
    try {
      input = JSON.parse(input)
    } catch {}
  }
  return { tool: typeof tool === "string" && tool ? tool : "call", input }
}

export interface SessionContextSnapshot {
  readonly systemText: string
  readonly agent: string
  readonly toolSignature: string
  readonly tools: Record<string, { readonly description: string; readonly input: any }>
  readonly mcpSafeToOriginal: Map<string, string>
  readonly mcpDescriptors: McpToolDescriptor[]
}

export interface SessionPublicState {
  readonly sessionID: string
  readonly mode: AcpMode
  readonly codeModeEnabled: boolean
  readonly starting: boolean
  readonly acpSessionId: string | null
  readonly connected: boolean
  readonly busy: boolean
  readonly modelCount: number
  readonly relayedToolCount: number
  readonly lastError: string | null
  readonly cooldownUntil: number | null
}

interface PendingMcpCall {
  readonly toolCallId: string
  readonly mcpName: string
  readonly openCodeToolName: string
  readonly args: unknown
  emittedToOpenCode: boolean
  resolved: boolean
  readonly resolve: (res: McpCallToolResult) => void
  abortCleanup?: () => void
  readonly userQuestion?: boolean
  /** agy's own pending ask_question call, closed when the question is shown. */
  readonly nativeToolCallId?: string
  /**
   * Question relayed to OpenCode while agy's own ask_question call could not
   * be identified: flush even if other native tools are still open, so the
   * user is actually asked instead of the turn hanging.
   */
  readonly bypassNativeTools?: boolean
}

interface ActiveTurn {
  controller?: ReadableStreamDefaultController<LanguageModelV3StreamPart>
  controllerCleanup?: () => void
  readonly bufferedParts: LanguageModelV3StreamPart[]
  openTextId?: string
  openReasoningId?: string
  partSeq: number
  readonly activeNativeTools: Map<string, string>
  /** Searchable title/name/input of native tool calls, to find agy's ask_question call. */
  nativeToolText?: Map<string, string>
  readonly relayedUpdateIds: Set<string>
  readonly pendingMcpCalls: Map<string, PendingMcpCall>
  readonly dispatchedCallIds: Set<string>
  flushTimer?: ReturnType<typeof setTimeout>
  promptSettled: boolean
  abortedOnApiError?: boolean
  promptResult?: AcpPromptResult
  promptError?: Error
  /** Set once any model output (text, reasoning, tool) reached the stream: a quota retry would duplicate it. */
  hasContent?: boolean
  /** Native `call_mcp_tool` calls identified as wrappers of relayed OpenCode calls (they must not block the flush). */
  relayWrapperIds?: Set<string>
}

interface BridgeSession {
  readonly sessionID: string
  cwd: string
  mode: AcpMode
  codeModeEnabled: boolean
  acpSessionId?: string
  proc?: AcpProcess
  lastModelId?: string
  lastModeApplied?: AcpMode
  lastError: string | null
  lastTitleSent?: string
  /** A title lookup/update is running: later suggestions are dropped so they cannot race it. */
  titleUpdating?: boolean
  contextSnapshot?: SessionContextSnapshot
  activeTurn?: ActiveTurn
  startLock?: Promise<void>
  /** Bumped by resetSession to invalidate in-flight ensureAcpSession starts. */
  startGeneration: number
  /**
   * Settles when the latest resetSession cleanup (including runStorageRemove)
   * finishes. Joiners and stale-start retries await it before reading storage
   * or spawning, so a replacement session never resumes a half-torn-down id.
   */
  resetLock?: Promise<void>
  /**
   * Set when a fresh `agy acp` session is installed while the OpenCode thread
   * already has prior turns (e.g. resume failed during a background warm).
   * Consumed by the next real turn, which restores context via text handoff.
   */
  pendingFreshHandoff?: boolean
  /** Warming can create a session before its first prompt is dispatched. */
  pendingPreambleSessionId?: string
  /**
   * Settles when the latest `proc.prompt()` so a follow-up turn can wait for a
   * cancelled prompt to settle server-side before sending a new prompt on
   * the same live proc. Never rejects; cleared on settle.
   */
  settlingPrompt?: Promise<void>
  /** Foreground reservations held by live doStream turns (excluded from idle LRU). */
  foregroundCount?: number
  lastContextUsed?: number
  /**
   * Signature of the MCP tool set actually served to `acpSessionId` at
   * session/new time (`agy acp` fetches `tools/list` once and caches it).
   * Compared against the live snapshot in `ensureAcpSession` so a warmed
   * empty-list session (or a mid-session tool change) forces a fresh ACP
   * session instead of reusing a stale 0-tool id.
   */
  acpToolsSignature?: string
  /** Antigravity account this OpenCode session runs on (multi-account). */
  accountId?: string
  /** Account the installed `proc` was spawned with. */
  procAccountId?: string
  /** Account named by the current turn's model (`<model>@<account>`): no automatic rotation. */
  pinnedAccountId?: string
}

interface WarmSpare {
  proc: AcpProcess
  cwd: string
  holder: { owner?: BridgeSession }
  accountId: string
}

/**
 * True for agy tool calls that only wrap a relayed OpenCode tool call. agy
 * 1.5.26 loads client MCP servers lazily, so a relayed call shows up as its
 * own `call_mcp_tool` with `ServerName: "oc"` instead of `mcp_oc_<tool>`.
 * Treating that wrapper as an open native tool deadlocks the relay: the flush
 * waits for the wrapper, and the wrapper waits for the relayed result.
 */
export function isOcRelayToolCall(name: string, rawInput: unknown): boolean {
  if (name.startsWith("mcp_oc_")) return true
  if (name !== "call_mcp_tool") return false
  const input = rawInput && typeof rawInput === "object" ? (rawInput as Record<string, unknown>) : undefined
  const server = input?.ServerName ?? input?.serverName ?? input?.server_name ?? input?.server
  return server === "oc"
}

/** Finish reason of a turn that stopped on quota and moved to another account; the stream wrapper retries it. */
export const ACCOUNT_ROTATED_FINISH = "account_rotated"

/** Upstream errors that mean the account ran out of quota (as opposed to a transient failure). */
const ACCOUNT_QUOTA_PATTERN = /RESOURCE_EXHAUSTED|Individual quota reached|\(code 429\)/i

const STORAGE_KEY_PREFIX = "antigravity-acp:session:"
const PREAMBLE_STORAGE_KEY_PREFIX = "antigravity-acp:preamble:"
const ACCOUNT_STORAGE_KEY_PREFIX = "antigravity-acp:account:"
const COOLDOWN_STORAGE_KEY = "antigravity-acp:cooldown"
const MODEL_CATALOG_STORAGE_KEY = "antigravity-acp:model-catalog:v1"
const MODEL_CATALOG_TTL_MS = 6 * 60 * 60 * 1000
// OpenCode's placeholder title: absent, or exactly "New session - <ISO time>" / "Child session - <ISO time>".
const DEFAULT_SESSION_TITLE_RE =
  /^(New session|Child session) - \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/

function isDefaultSessionTitle(title: unknown): boolean {
  return title === undefined || (typeof title === "string" && DEFAULT_SESSION_TITLE_RE.test(title))
}

// `session/resume` may fall back to `session/new` only when the stored session itself is the problem: unknown
// session (-32002) or unsupported method (-32601) per the ACP error codes, or the -32603 "Failed to read session"
// that `agy acp` 1.5.25 answers for a stored session it cannot read. Auth (-32000), quota, timeouts, process exits
// and other internal errors say nothing about the stored session and must not start a new conversation.
function mayFallBackToNewSession(err: unknown): boolean {
  if (isStructuredQuotaError(err)) return false
  const e = err as { acpCode?: unknown; message?: unknown } | null | undefined
  if (e?.acpCode === -32002 || e?.acpCode === -32601) return true
  return e?.acpCode === -32603 && typeof e.message === "string" && /failed to read session/i.test(e.message)
}

/**
 * Thrown when `session/resume` fails for a reason that is not about the stored session. It is turned into a local
 * status message instead of a rejected stream, because OpenCode Core retries a failed model call.
 */
class AcpResumeFailedError extends Error {
  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause))
    this.name = "AcpResumeFailedError"
  }
}

/**
 * Upper bound on idle pre-warmed sessions. Clicking across many sessions must
 * not accumulate unbounded `agy acp` children; the LRU victim is torn down via
 * resetSession (never a session with an active turn or an in-flight start).
 */
const MAX_IDLE_WARMED_SESSIONS = 2

export type QuotaBucket = "claude-gpt" | "gemini" | "other"

type CooldownBucket = QuotaBucket | "global"

const COOLDOWN_BUCKETS: readonly CooldownBucket[] = ["global", "claude-gpt", "gemini", "other"]

/**
 * Upper bound for waiting on a previously cancelled ACP prompt to settle
 * server-side before a follow-up turn sends a new prompt on the same live
 * proc. If it hangs, the proc is torn down so the replacement starts clean.
 */
const SETTLING_PROMPT_TIMEOUT_MS = 2000

/**
 * Maps a model ID to its upstream quota pool. Claude & GPT models share one
 * pool, Gemini & Orchestrator models share another, everything else is "other".
 */
export function quotaBucketForModel(modelID: string): QuotaBucket {
  const id = (modelID ?? "").toLowerCase()
  if (id.includes("claude") || id.includes("gpt")) return "claude-gpt"
  if (id.includes("gemini") || id.includes("orchestrator")) return "gemini"
  return "other"
}

/**
 * Fatal/auth-level errors trip the "global" cooldown (all models blocked).
 * Everything else reaching the breaker is pool quota exhaustion.
 */
function isGlobalBreakerError(message: string): boolean {
  return /\(code 403\)|PERMISSION_DENIED/i.test(message)
}

let sharedCatalog: readonly AcpDiscoveredModel[] | undefined
let sharedCatalogUpdatedAt = 0
let sharedDiscoveryPromise: Promise<readonly AcpDiscoveredModel[]> | undefined

export function resetSharedCatalogForTests(): void {
  sharedCatalog = undefined
  sharedCatalogUpdatedAt = 0
  sharedDiscoveryPromise = undefined
}

function isValidCatalog(raw: unknown): raw is readonly AcpDiscoveredModel[] {
  if (!Array.isArray(raw) || raw.length === 0) return false
  return raw.every(
    (item) =>
      item &&
      typeof item === "object" &&
      typeof (item as any).id === "string" &&
      typeof (item as any).name === "string" &&
      typeof (item as any).defaultAcpModelId === "string" &&
      Array.isArray((item as any).variants),
  )
}

function normalizeCatalog(models: readonly AcpDiscoveredModel[]): readonly AcpDiscoveredModel[] {
  return models.map((m) => ({
    ...m,
    family: m.family || m.id,
  }))
}

function catalogSignature(models: readonly AcpDiscoveredModel[]): string {
  return JSON.stringify(models.map((m) => [m.id, m.name, m.family, m.defaultAcpModelId, m.variants]))
}

function buildUsage(
  raw?: AcpPromptResult["usage"],
  activeContextUsed?: number,
): LanguageModelV3Usage {
  const r = raw as (NonNullable<AcpPromptResult["usage"]> & Record<string, unknown>) | undefined
  const asNum = (v: unknown): number | undefined =>
    typeof v === "number" && Number.isFinite(v) ? v : undefined
  const rawInput = asNum(r?.inputTokens) ?? asNum(r?.input_tokens)
  const rawOutput = asNum(r?.outputTokens) ?? asNum(r?.output_tokens)
  const rawTotal = asNum(r?.totalTokens) ?? asNum(r?.total_tokens)
  const rawCacheRead = asNum(r?.cachedReadTokens) ?? asNum(r?.cached_read_tokens)
  const rawCacheWrite = asNum(r?.cachedWriteTokens) ?? asNum(r?.cached_write_tokens)
  const reasoning = asNum(r?.thoughtTokens) ?? asNum(r?.thought_tokens)
  const derivedInputFromTotal =
    rawTotal !== undefined && rawOutput !== undefined
      ? Math.max(0, rawTotal - rawOutput)
      : undefined
  const fallbackContext =
    typeof activeContextUsed === "number" &&
    Number.isFinite(activeContextUsed) &&
    activeContextUsed > 0
      ? activeContextUsed
      : undefined
  const inputTotal = rawInput ?? derivedInputFromTotal ?? fallbackContext
  const cacheRead =
    rawCacheRead !== undefined && inputTotal !== undefined
      ? Math.min(rawCacheRead, inputTotal)
      : rawCacheRead
  const cacheWrite =
    rawCacheWrite !== undefined && inputTotal !== undefined
      ? Math.min(rawCacheWrite, Math.max(0, inputTotal - (cacheRead ?? 0)))
      : rawCacheWrite
  const outputTotal = rawOutput
  const noCache =
    inputTotal !== undefined
      ? Math.max(0, inputTotal - (cacheRead ?? 0) - (cacheWrite ?? 0))
      : undefined
  const text =
    outputTotal !== undefined ? Math.max(0, outputTotal - (reasoning ?? 0)) : undefined
  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  }
}

function sanitizeMcpToolName(name: string, used: Set<string>): string {
  let base = name.replace(/[^a-zA-Z0-9_-]/g, "_")
  if (!base) base = "tool"
  let candidate = base
  let n = 2
  while (used.has(candidate)) {
    candidate = `${base}_${n++}`
  }
  used.add(candidate)
  return candidate
}

function enrichMcpToolDescription(toolName: string, rawDescription: string): string {
  const base = rawDescription.trim() || `OpenCode tool: ${toolName}`
  if (toolName === "subagent") {
    return `${base}\n\nOpenCode agents include "explore" (read-only search/review), "general", "build", and "plan". Optional \`model\` uses "<provider>/<modelID>" (run \`opencode models\` only if you need to look up an exact model ID).`
  }
  if (toolName === "execute") {
    return `${base}\n\nOpenCode Code Mode JavaScript runtime: call \`await tools.<namespace>.<tool>(...)\` or \`await search({ query })\` to inspect hidden MCP and workspace tool namespaces.`
  }
  return base
}

function buildDescriptors(
  tools: Record<string, { readonly description: string; readonly input: any }>,
  includeNativeShadowed: boolean,
): { mcpDescriptors: McpToolDescriptor[]; mcpSafeToOriginal: Map<string, string> } {
  const used = new Set<string>()
  const mcpSafeToOriginal = new Map<string, string>()
  const mcpDescriptors: McpToolDescriptor[] = []

  for (const [toolName, info] of Object.entries(tools)) {
    if (toolName === ACP_PROVIDER_ID) continue
    if (!includeNativeShadowed && NATIVE_SHADOWED_TOOLS.has(toolName)) continue
    if (isHiddenFromAgy(toolName)) continue
    const safeName = sanitizeMcpToolName(toolName, used)
    mcpSafeToOriginal.set(safeName, toolName)
    mcpDescriptors.push({
      name: safeName,
      description: enrichMcpToolDescription(toolName, info.description || ""),
      inputSchema: info.input,
    })
  }
  return { mcpDescriptors, mcpSafeToOriginal }
}

/**
 * Signature of the MCP tool set that `agy acp` actually sees for a session
 * (`tools/list` is fetched once at session/new and cached per acpSessionId).
 * Pure ACP is a constant; Code Mode fingerprints the live snapshot so a
 * warmed empty-list session or a mid-session tool change is detectable.
 */
function acpToolsSignatureFor(s: BridgeSession, gateway = false): string {
  if (!s.codeModeEnabled) return "pure"
  // OpenCode serves the gateway list itself (Code Mode's execute and the
  // session's direct tools), so it never starts empty, and calls resolve by
  // name when they run: a list agy cached earlier needs no session refresh.
  if (gateway) return "code:gateway"
  const snap = s.contextSnapshot
  if (!snap) return "code:__missing__"
  return `code:${snap.toolSignature}`
}

function extractToolContentText(update: AcpSessionUpdate): unknown {
  if (update.rawOutput !== undefined) return update.rawOutput
  if (Array.isArray(update.content)) {
    const texts: string[] = []
    for (const block of update.content as any[]) {
      if (block?.type === "text" && typeof block.text === "string") texts.push(block.text)
      else if (block?.content?.type === "text" && typeof block.content.text === "string") {
        texts.push(block.content.text)
      } else {
        texts.push(JSON.stringify(block))
      }
    }
    if (texts.length > 0) return texts.join("\n")
  }
  return { status: update.status ?? "completed", title: update.title }
}

export class SessionBridgeManager {
  readonly mcpRelay: McpRelayServer
  private sessions = new Map<string, BridgeSession>()
  private catalog: readonly AcpDiscoveredModel[] = FALLBACK_MODELS
  private onStateChanged?: (sessionID: string) => void
  private onCatalogChanged?: () => void
  private discoverModelsFn: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>
  private createProcFn: (options: AcpProcessOptions) => AcpProcess
  private cooldownsByBucket = new Map<CooldownBucket, { until: number; reason: string }>()
  private cooldownLoadPromise?: Promise<void> | null
  private disposed = false
  private activeProcs = new Set<AcpProcess>()
  private intentionallyDisposed = new WeakSet<AcpProcess>()
  private warmSpare?: WarmSpare
  private warmSpareLock?: Promise<void>
  /**
   * OpenCode session IDs whose proc was installed by a background warm and
   * which have not run a real turn yet (LRU order, oldest first). Bounded by
   * MAX_IDLE_WARMED_SESSIONS so clicking across sessions can't accumulate
   * unbounded idle `agy acp` children.
   */
  private warmedIdleSessions: string[] = []
  private readonly readPreamble: typeof readAcpPreamble
  private readonly accountsConfig: AcpAccountsConfig
  /**
   * Bypass all permissions: spawn `agy acp --dangerously-skip-permissions` and
   * run the "Auto" approval mode as agy's `default` mode, because agy's `auto`
   * mode turns the terminal sandbox on (no network, hidden paths).
   */
  readonly bypassPermissions: boolean
  /** OpenCode serves the `oc` MCP server itself (`ctx.mcp.serve`); otherwise the relay round trip is used. */
  readonly directGateway: boolean
  /** Per OpenCode session: summary of the Code Mode catalog from the `oc` server's `initialize`, added to `execute`. */
  private ocCatalogSummary = new Map<string, string>()
  /** `${accountId}\0${bucket}` → time until which the account is skipped for that quota pool. */
  private accountExhausted = new Map<string, number>()
  /** Account that last worked per quota pool: new sessions start there. */
  private preferredAccount = new Map<QuotaBucket, string>()

  constructor(
    private readonly ctx: Plugin.Context,
    private readonly defaultCwd: string,
    onStateChanged?: (sessionID: string) => void,
    options?: {
      readonly onCatalogChanged?: () => void
      readonly discoverModels?: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>
      /** Injectable proc factory for tests; defaults to real `AcpProcess`. */
      readonly createProc?: (options: AcpProcessOptions) => AcpProcess
      readonly readPreamble?: typeof readAcpPreamble
      /** Multi-account config; defaults to the accounts file (single default login when absent). */
      readonly accounts?: AcpAccountsConfig
    },
  ) {
    this.accountsConfig = options?.accounts ?? loadAccountsConfig()
    this.bypassPermissions =
      this.accountsConfig.bypassPermissions === true || process.env.ANTIGRAVITY_ACP_BYPASS_PERMISSIONS === "1"
    this.onStateChanged = onStateChanged
    this.onCatalogChanged = options?.onCatalogChanged
    this.discoverModelsFn = options?.discoverModels ?? ((cwd) => discoverAcpModels(cwd))
    this.createProcFn = options?.createProc ?? ((opts) => new AcpProcess(opts))
    this.readPreamble = options?.readPreamble ?? readAcpPreamble
    if (sharedCatalog && sharedCatalog.length > 0) {
      this.catalog = sharedCatalog
    }
    // OpenCode with `ctx.mcp.serve` runs the session's tools in-process as its
    // own MCP server: agy's calls return directly, without ending the model
    // step for OpenCode to run the tool and resume. Older OpenCode keeps the relay.
    const mcp = (ctx as any)?.mcp
    this.directGateway =
      typeof mcp?.serve === "function" && process.env.ANTIGRAVITY_ACP_TOOL_GATEWAY !== "relay"
    this.mcpRelay = new McpRelayServer({
      getTools: (sessionID) => {
        const s = this.sessions.get(sessionID)
        return s?.contextSnapshot?.mcpDescriptors ?? []
      },
      callTool: (sessionID, toolName, args, signal) =>
        this.handleIncomingMcpCall(sessionID, toolName, args, signal),
      ...(this.directGateway
        ? {
            serve: async (sessionID: string, message: unknown, signal: AbortSignal) => {
              const response = await Effect.runPromise(
                mcp.serve({ sessionID, message, exclude: GATEWAY_EXCLUDED_TOOLS }) as Effect.Effect<unknown>,
                { signal },
              )
              const method = String((message as { method?: unknown } | null)?.method ?? "")
              if (method === "initialize") {
                const instructions = (response as { result?: { instructions?: unknown } } | undefined)?.result
                  ?.instructions
                if (typeof instructions === "string") {
                  const summary = summarizeCodeModeCatalog(instructions)
                  if (summary) this.ocCatalogSummary.set(sessionID, summary)
                }
              }
              return adaptOcResponseForAgy(response, method, this.ocCatalogSummary.get(sessionID))
            },
          }
        : {}),
    })
  }

  async start(): Promise<void> {
    // Lazy: only start the loopback relay when at least one session has
    // Code Mode enabled. Pure ACP opt-out sessions never need it.
    for (const s of this.sessions.values()) {
      if (s.codeModeEnabled) {
        await this.mcpRelay.start()
        return
      }
    }
  }

  getModels(): readonly AcpDiscoveredModel[] {
    return this.catalog
  }

  async loadCachedModels(): Promise<{ readonly stale: boolean; readonly changed: boolean }> {
    if (sharedCatalog && sharedCatalog.length > 0) {
      const prevSig = catalogSignature(this.catalog)
      this.catalog = sharedCatalog
      return {
        stale: Date.now() - sharedCatalogUpdatedAt > MODEL_CATALOG_TTL_MS,
        changed: prevSig !== catalogSignature(sharedCatalog),
      }
    }

    try {
      const raw = (await Effect.runPromise(
        this.ctx.storage.get(MODEL_CATALOG_STORAGE_KEY),
      )) as { readonly updatedAt?: unknown; readonly models?: unknown } | undefined
      if (raw && typeof raw === "object" && isValidCatalog(raw.models)) {
        const normalized = normalizeCatalog(raw.models)
        const updatedAt = typeof raw.updatedAt === "number" ? raw.updatedAt : 0
        const prevSig = catalogSignature(this.catalog)
        sharedCatalog = normalized
        sharedCatalogUpdatedAt = updatedAt
        this.catalog = normalized
        return {
          stale: Date.now() - updatedAt > MODEL_CATALOG_TTL_MS,
          changed: prevSig !== catalogSignature(normalized),
        }
      }
    } catch {}

    return { stale: true, changed: false }
  }

  private async persistCatalog(
    models: readonly AcpDiscoveredModel[],
    updatedAt: number,
  ): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(MODEL_CATALOG_STORAGE_KEY, {
          version: 1,
          updatedAt,
          models: models as unknown as any,
        }),
      )
    } catch {}
  }

  async refreshModels(options?: {
    readonly force?: boolean
  }): Promise<{ readonly models: readonly AcpDiscoveredModel[]; readonly changed: boolean }> {
    if (
      !options?.force &&
      sharedCatalog &&
      sharedCatalog.length > 0 &&
      Date.now() - sharedCatalogUpdatedAt <= MODEL_CATALOG_TTL_MS
    ) {
      const changed = catalogSignature(this.catalog) !== catalogSignature(sharedCatalog)
      this.catalog = sharedCatalog
      return { models: this.catalog, changed }
    }

    if (!sharedDiscoveryPromise) {
      sharedDiscoveryPromise = (async () => {
        const discovered = await this.discoverModelsFn(this.defaultCwd)
        const normalized = normalizeCatalog(discovered)
        if (normalized.length > 0) {
          const updatedAt = Date.now()
          sharedCatalog = normalized
          sharedCatalogUpdatedAt = updatedAt
          await this.persistCatalog(normalized, updatedAt)
        }
        return normalized
      })().finally(() => {
        sharedDiscoveryPromise = undefined
      })
    }

    const normalized = await sharedDiscoveryPromise
    if (normalized.length === 0) {
      return { models: this.catalog, changed: false }
    }

    const prevSig = catalogSignature(this.catalog)
    this.catalog = normalized
    const changed = prevSig !== catalogSignature(normalized)
    return { models: normalized, changed }
  }

  async refreshModelsInBackground(): Promise<boolean> {
    try {
      const { changed } = await this.refreshModels({ force: false })
      if (!this.disposed && changed) {
        this.onCatalogChanged?.()
      }
      return changed
    } catch {
      return false
    }
  }

  hasSession(sessionID: string): boolean {
    return this.sessions.has(sessionID)
  }

  /**
   * Loads persisted per-bucket cooldowns once and shares the in-flight read:
   * concurrent callers await the same promise, so nobody proceeds on a
   * half-hydrated map and the storage read happens exactly once.
   */
  private loadPersistedCooldown(): Promise<void> {
    if (!this.cooldownLoadPromise) {
      this.cooldownLoadPromise = (async () => {
        const read = async (key: string): Promise<unknown> => {
          try {
            return await Effect.runPromise(this.ctx.storage.get(key))
          } catch {
            return undefined
          }
        }
        const applyRecord = (bucket: CooldownBucket, val: unknown) => {
          if (val && typeof val === "object") {
            const { until, reason } = val as { readonly until?: unknown; readonly reason?: unknown }
            if (typeof until === "number" && until > Date.now()) {
              const cur = this.cooldownsByBucket.get(bucket)
              if (!cur || until > cur.until) {
                this.cooldownsByBucket.set(bucket, {
                  until,
                  reason: typeof reason === "string" ? reason : "upstream error",
                })
              }
            }
          }
        }
        // Legacy single-key shape (pre-bucket) migrates into the global bucket.
        applyRecord("global", await read(COOLDOWN_STORAGE_KEY))
        for (const bucket of COOLDOWN_BUCKETS) {
          applyRecord(bucket, await read(`${COOLDOWN_STORAGE_KEY}:${bucket}`))
        }
      })()
    }
    return this.cooldownLoadPromise
  }

  private persistCooldownForBucket(bucket: CooldownBucket, until: number, reason: string): void {
    try {
      Effect.runFork(
        this.ctx.storage
          .set(`${COOLDOWN_STORAGE_KEY}:${bucket}`, { until, reason })
          .pipe(Effect.catch(() => Effect.void)),
      )
    } catch {}
  }

  private tripCircuitBreaker(
    reason: string,
    bucket: CooldownBucket = "global",
  ): { until: number; reason: string } {
    const until = Date.now() + 60_000
    const trimmed = reason.trim().slice(0, 180)
    this.cooldownsByBucket.set(bucket, { until, reason: trimmed })
    this.persistCooldownForBucket(bucket, until, trimmed)
    return { until, reason: trimmed }
  }

  /** Effective cooldown for a model: the global breaker wins, else its quota pool. */
  private cooldownForModel(modelID: string): { until: number; reason: string } | undefined {
    const now = Date.now()
    const g = this.cooldownsByBucket.get("global")
    if (g && g.until > now) return g
    const b = this.cooldownsByBucket.get(quotaBucketForModel(modelID))
    if (b && b.until > now) return b
    return undefined
  }

  private activeCooldownForSession(s: BridgeSession | undefined): { until: number; reason: string } | undefined {
    const now = Date.now()
    const g = this.cooldownsByBucket.get("global")
    if (g && g.until > now) return g
    const bucket = s?.lastModelId ? quotaBucketForModel(s.lastModelId) : undefined
    if (bucket) {
      const b = this.cooldownsByBucket.get(bucket)
      if (b && b.until > now) return b
    }
    return undefined
  }

  private getOrCreateSession(sessionID: string): BridgeSession {
    let s = this.sessions.get(sessionID)
    if (!s) {
      s = {
        sessionID,
        cwd: this.defaultCwd,
        mode: "auto",
        codeModeEnabled: true,
        lastError: null,
        startGeneration: 0,
      }
      this.sessions.set(sessionID, s)
    }
    return s
  }

  /** Mode sent to agy. With bypassPermissions, "auto" becomes "default" so agy does not sandbox commands. */
  private agyMode(mode: AcpMode): AcpMode {
    return this.bypassPermissions && mode === "auto" ? "default" : mode
  }

  // ---- Multi-account -------------------------------------------------------

  /** IDs of the configured accounts, in order. */
  accountIds(): readonly string[] {
    return this.accountsConfig.accounts.map((a) => a.id)
  }

  /**
   * Quota stop on an account-pinned model: the user chose the account, so the
   * session does not move. The account is skipped by automatic sessions for
   * this pool, and no pool-wide cooldown is tripped, so the same model on
   * another account can be picked right away.
   */
  private finishPinnedQuota(s: BridgeSession, turn: ActiveTurn, bucket: QuotaBucket, detail: string): void {
    const account = s.pinnedAccountId!
    this.accountExhausted.set(`${account}\0${bucket}`, Date.now() + this.accountsConfig.exhaustedMs)
    const others = this.accountsConfig.accounts.map((a) => a.id).filter((id) => id !== account)
    const hint = others.length > 0 ? ` Pick the same model for another account, such as "(${others[0]})".` : ""
    s.lastError = `Account "${account}" hit its ${bucket} quota.`
    this.finishTurnCleanStop(
      s,
      turn,
      `Antigravity account "${account}" hit its ${bucket} quota.${hint}\n${detail.trim()}`,
      "quota_account_pinned",
    )
  }

  private accountById(id: string | undefined): AcpAccount | undefined {
    if (!id) return undefined
    return this.accountsConfig.accounts.find((a) => a.id === id)
  }

  private isAccountExhausted(accountId: string, bucket: QuotaBucket): boolean {
    const until = this.accountExhausted.get(`${accountId}\0${bucket}`)
    return until !== undefined && until > Date.now()
  }

  /**
   * Next usable account for a quota pool: the pool's preferred account first,
   * then the configured order (wrapping around), skipping `exclude` and any
   * account that recently hit this pool's limit.
   */
  private pickAccount(bucket: QuotaBucket, exclude?: string): AcpAccount | undefined {
    const list = this.accountsConfig.accounts
    const preferred = this.preferredAccount.get(bucket)
    const start = Math.max(0, list.findIndex((a) => a.id === preferred))
    for (let i = 0; i < list.length; i++) {
      const a = list[(start + i) % list.length]!
      if (a.id === exclude) continue
      if (this.isAccountExhausted(a.id, bucket)) continue
      return a
    }
    return undefined
  }

  /** Account for spawning a proc when the turn's model is not known yet (warm-up). */
  private spawnAccountId(bucket: QuotaBucket = "gemini"): string {
    return this.pickAccount(bucket)?.id ?? this.accountsConfig.accounts[0]!.id
  }

  private procAccountOptions(accountId: string): Pick<AcpProcessOptions, "extraArgs" | "extraEnv"> {
    const account = this.accountById(accountId)
    return { extraArgs: accountArgs(account), extraEnv: accountEnv(account) }
  }

  /**
   * Drops the session's live proc and stored ACP session id so the next start
   * spawns under `accountId`. A different account owns a different
   * conversation store, so the old id must never be resumed there; the fresh
   * session restores history through the plain-text handoff.
   */
  private moveSessionToAccount(s: BridgeSession, accountId: string): void {
    const proc = s.proc
    const sid = s.acpSessionId
    s.proc = undefined
    s.acpSessionId = undefined
    s.procAccountId = undefined
    s.lastModelId = undefined
    s.lastModeApplied = undefined
    s.acpToolsSignature = undefined
    s.settlingPrompt = undefined
    s.accountId = accountId
    if (proc) {
      this.intentionallyDisposed.add(proc)
      this.activeProcs.delete(proc)
      if (!proc.isClosed) {
        if (sid) proc.notifyCancel(sid)
        proc.killImmediate()
      }
    }
    // ensureAcpSession waits on resetLock before reading storage, so the
    // replacement never resumes the old account's session id.
    const removal: Promise<void> = this.runStorageRemove(s.sessionID).catch(() => {})
    s.resetLock = removal
    void removal.finally(() => {
      if (s.resetLock === removal) s.resetLock = undefined
    })
  }

  /**
   * Picks the account a turn runs on. A session stays on its account until
   * that account hits the turn's quota pool; then it moves to the next one.
   * With every account exhausted it stays put and the normal quota breaker
   * handles the failure.
   */
  private assignAccountForTurn(s: BridgeSession, bucket: QuotaBucket, pinned?: string): void {
    const hasLiveState = Boolean(s.proc || s.acpSessionId)
    if (pinned && this.accountById(pinned)) {
      const onAccount = this.accountById(s.accountId)?.id ?? this.accountById(s.procAccountId)?.id
      if (hasLiveState && onAccount !== undefined && onAccount !== pinned) this.moveSessionToAccount(s, pinned)
      else if (hasLiveState && onAccount === undefined && pinned !== this.accountsConfig.accounts[0]!.id) {
        this.moveSessionToAccount(s, pinned)
      } else s.accountId = pinned
      return
    }
    // A session that already runs (or has a stored id) without a recorded
    // account is on the first account: that is where it was started.
    const currentId =
      this.accountById(s.accountId)?.id ??
      this.accountById(s.procAccountId)?.id ??
      (hasLiveState ? this.accountsConfig.accounts[0]!.id : undefined)
    if (currentId && !this.isAccountExhausted(currentId, bucket)) {
      s.accountId = currentId
      return
    }
    const next = this.pickAccount(bucket)
    if (!next) {
      s.accountId = currentId ?? this.accountsConfig.accounts[0]!.id
      return
    }
    if (currentId && next.id !== currentId && hasLiveState) this.moveSessionToAccount(s, next.id)
    else s.accountId = next.id
  }

  /**
   * Marks the session's account as exhausted for `bucket` and moves the
   * session to the next usable account. Returns that account, or undefined
   * when there is only one account or every other one is exhausted too.
   */
  private rotateAccountOnQuota(s: BridgeSession, bucket: QuotaBucket, message: string): AcpAccount | undefined {
    if (this.accountsConfig.accounts.length < 2) return undefined
    // Only real quota exhaustion moves accounts. Other upstream errors that
    // match API_ERROR_ABORT_PATTERN (transient 5xx, overload) keep the
    // upstream 60s pool breaker and leave the account and session alone.
    if (!ACCOUNT_QUOTA_PATTERN.test(message)) return undefined
    const current = s.accountId ?? this.accountsConfig.accounts[0]!.id
    this.accountExhausted.set(`${current}\0${bucket}`, Date.now() + this.accountsConfig.exhaustedMs)
    const next = this.pickAccount(bucket, current)
    if (!next) return undefined
    this.preferredAccount.set(bucket, next.id)
    this.moveSessionToAccount(s, next.id)
    return next
  }

  /**
   * Ends a quota-stopped turn after moving to another account. Without prior
   * output the turn is closed with ACCOUNT_ROTATED_FINISH, which the stream
   * wrapper replaces with a retry on the new account; with prior output a
   * retry would duplicate it, so the user is asked to send again.
   */
  private finishTurnAfterRotation(
    s: BridgeSession,
    turn: ActiveTurn,
    bucket: QuotaBucket,
    from: string,
    to: AcpAccount,
    detail: string,
  ): void {
    s.lastError = `Account "${from}" hit its ${bucket} quota; switched to "${to.id}".`
    // Not tagged localStatus: the notice shares an assistant message with real
    // model output, and a localStatus part drops that whole message from the
    // text handoff that restores history on the new account.
    if (turn.hasContent) {
      this.finishTurnCleanStop(
        s,
        turn,
        `Antigravity account "${from}" hit its ${bucket} quota; switched to account "${to.id}". Send your message again to continue:\n${detail.trim()}`,
        "quota_account_switched",
      )
      return
    }
    this.finishTurnCleanStop(
      s,
      turn,
      `[Antigravity] account "${from}" hit its ${bucket} quota → retrying on account "${to.id}".\n\n`,
      ACCOUNT_ROTATED_FINISH,
      false,
      `rotation_${Date.now()}`,
    )
  }

  /**
   * Pipes a turn's stream and, when it ends with ACCOUNT_ROTATED_FINISH, runs
   * the same request again on the account the session moved to. Bounded by
   * the number of accounts, so it cannot loop.
   */
  withAccountRotationRetry(
    first: ReadableStream<LanguageModelV3StreamPart>,
    again: () => Promise<{ stream: ReadableStream<LanguageModelV3StreamPart> }>,
  ): ReadableStream<LanguageModelV3StreamPart> {
    const maxRetries = this.accountsConfig.accounts.length - 1
    if (maxRetries < 1) return first
    let reader = first.getReader()
    let retries = 0
    let started = false
    return new ReadableStream<LanguageModelV3StreamPart>({
      pull: async (controller) => {
        for (;;) {
          let next: ReadableStreamReadResult<LanguageModelV3StreamPart>
          try {
            next = await reader.read()
          } catch (err) {
            controller.error(err)
            return
          }
          if (next.done) {
            controller.close()
            return
          }
          const part = next.value
          if (part.type === "stream-start") {
            if (started) continue
            started = true
          }
          if (
            part.type === "finish" &&
            part.finishReason?.raw === ACCOUNT_ROTATED_FINISH &&
            retries < maxRetries
          ) {
            retries++
            try {
              reader.releaseLock()
            } catch {}
            try {
              reader = (await again()).stream.getReader()
            } catch (err) {
              controller.error(err)
              return
            }
            continue
          }
          controller.enqueue(part)
          return
        }
      },
      cancel: async (reason) => {
        try {
          await reader.cancel(reason)
        } catch {}
      },
    })
  }

  // --------------------------------------------------------------------------

  updateContextSnapshot(
    sessionID: string,
    input: {
      readonly systemText: string
      readonly agent: string
      readonly tools: Record<string, { readonly description: string; readonly input: any }>
    },
  ): void {
    const s = this.getOrCreateSession(sessionID)
    // Fingerprint keys AND descriptions AND schemas: a same-keyed tool whose
    // description or input schema changed must rebuild the descriptors.
    const toolSignature = Object.entries(input.tools)
      .map(([name, info]) => {
        let schema: string
        try {
          const stringified = JSON.stringify(info.input ?? null)
          schema = typeof stringified === "string" ? stringified : String(typeof info.input)
        } catch {
          schema = String(typeof info.input)
        }
        return `${name}\0${info.description ?? ""}\0${schema}`
      })
      .sort()
      .join("\0")
    const prev = s.contextSnapshot
    if (
      prev &&
      prev.systemText === input.systemText &&
      prev.agent === input.agent &&
      prev.toolSignature === toolSignature
    ) {
      return
    }
    const { mcpDescriptors, mcpSafeToOriginal } = s.codeModeEnabled
      ? buildDescriptors(input.tools, false)
      : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() }
    s.contextSnapshot = {
      systemText: input.systemText,
      agent: input.agent,
      toolSignature,
      tools: input.tools,
      mcpDescriptors,
      mcpSafeToOriginal,
    }
  }

  isCircuitOpen(): boolean {
    const now = Date.now()
    for (const rec of this.cooldownsByBucket.values()) {
      if (rec.until > now) return true
    }
    return false
  }

  /**
   * Pre-warm `agy acp` in the background so the first real turn doesn't pay
   * a cold spawn. With a real session ID the session's own `ensureAcpSession`
   * runs (deduplicated via `s.startLock`); with an empty ID (unsaved new tab)
   * a spare initialized + authenticated proc is parked for the first real
   * `ses_...` session to claim. Never throws — the foreground turn surfaces
   * and retries any failure itself.
   *
   * Note: a warm may create the ACP session before `contextSnapshot` exists,
   * so `agy acp` caches an empty `tools/list`. The first real turn detects
   * the signature mismatch in `ensureAcpSession` and refreshes the session
   * on the same proc (no extra spawn) with the correct tools.
   */
  async warmSession(sessionID?: string): Promise<SessionPublicState> {
    if (this.disposed) return this.getState(sessionID ?? "")
    try {
      await this.loadPersistedCooldown()
    } catch {}
    if (this.isCircuitOpen()) return this.getState(sessionID ?? "")
    if (sessionID && sessionID.length > 0) {
      const s = this.getOrCreateSession(sessionID)
      if (!s.proc && !s.startLock) {
        // Pre-warm in the background; a real turn joins via startLock or reuses the install.
        // No retry on stale: if a reset invalidates this warm, it stays torn
        // down (the foreground turn re-warms on demand) instead of eagerly
        // reinstalling behind the reset. markFreshHandoff arms the text-handoff
        // restore in case resume fails and the fresh session owns no history.
        void this.ensureAcpSession(s, { retryOnStale: false, markFreshHandoff: true })
          .then(() => this.trackWarmedIdle(sessionID))
          .catch(() => {})
      }
      return this.getState(sessionID)
    }
    void this.ensureWarmSpare().catch(() => {})
    return this.getState("")
  }

  private ensureWarmSpare(): Promise<void> {
    if (this.disposed) return Promise.resolve()
    const existing = this.warmSpare
    if (existing && !existing.proc.isClosed) return Promise.resolve()
    if (existing) this.warmSpare = undefined
    if (this.warmSpareLock) return this.warmSpareLock
    const p = (async () => {
      const holder: { owner?: BridgeSession } = {}
      const spareAccountId = this.spawnAccountId()
      const proc = this.createProcFn({
        cwd: this.defaultCwd,
        dangerouslySkipPermissions: this.bypassPermissions,
        ...this.procAccountOptions(spareAccountId),
        onUpdate: (_sid, update) => {
          if (holder.owner) this.handleAcpUpdate(holder.owner, update)
        },
        onPermissionRequest: (params) =>
          holder.owner
            ? this.handlePermissionRequest(holder.owner, params)
            : Promise.resolve({ outcome: "cancelled" as const }),
        onElicitation: (params) =>
          holder.owner
            ? this.handleElicitation(holder.owner, params)
            : Promise.resolve({ action: "decline" as const }),
        onExit: (code, signal, tail) => {
          this.activeProcs.delete(proc)
          const owner = holder.owner
          if (owner && owner.proc === proc) {
            // Claimed and installed: standard session cleanup. Otherwise the
            // spare was superseded before install — just drop the slot.
            this.handleProcExit(owner, proc, code, signal, tail)
          } else if (this.warmSpare?.proc === proc) {
            this.warmSpare = undefined
          }
        },
      })
      this.activeProcs.add(proc)
      try {
        await proc.initialize()
        if (this.disposed) throw new PluginDisposedError()
        try {
          await proc.authenticate()
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err)
          if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
        }
        if (this.disposed) throw new PluginDisposedError()
        if (proc.isClosed) throw new Error("warmed agy acp closed before use")
        this.warmSpare = { proc, cwd: this.defaultCwd, holder, accountId: spareAccountId }
      } catch {
        this.activeProcs.delete(proc)
        try {
          await proc.dispose()
        } catch {}
        if (this.warmSpare?.proc === proc) this.warmSpare = undefined
      }
    })()
    this.warmSpareLock = p.finally(() => {
      this.warmSpareLock = undefined
    })
    return this.warmSpareLock
  }

  private async trackWarmedIdle(sessionID: string): Promise<void> {
    if (this.disposed) return
    const s = this.sessions.get(sessionID)
    // Only genuinely idle warmed sessions count: an in-flight start, a live
    // turn, a foreground reservation, a dead proc, or a torn-down session
    // means there's nothing to bound.
    if (!s || (s.foregroundCount ?? 0) > 0 || !s.proc || s.proc.isClosed || s.activeTurn || s.startLock || !s.acpSessionId) return
    this.untrackWarmedIdle(sessionID)
    this.warmedIdleSessions.push(sessionID)
    while (this.warmedIdleSessions.length > MAX_IDLE_WARMED_SESSIONS) {
      const victimID = this.warmedIdleSessions.find((id) => {
        const v = this.sessions.get(id)
        return (
          !!v &&
          !v.activeTurn &&
          !v.startLock &&
          !(v.foregroundCount && v.foregroundCount > 0) &&
          v.proc &&
          !v.proc.isClosed
        )
      })
      if (!victimID) break
      // Re-verify immediately before teardown so a turn that just started is
      // never interrupted by eviction.
      const victim = this.sessions.get(victimID)
      if (!victim || victim.activeTurn || victim.startLock || (victim.foregroundCount && victim.foregroundCount > 0)) break
      this.untrackWarmedIdle(victimID)
      try {
        // LRU eviction disposes ONLY the in-memory proc and clears s.proc —
        // it must NOT call resetSession / runStorageRemove, which would erase
        // the persisted acpSessionId needed for a later resume.
        const proc = victim.proc
        if (proc) {
          this.intentionallyDisposed.add(proc)
          this.activeProcs.delete(proc)
          if (victim.proc === proc) victim.proc = undefined
          if (!proc.isClosed) {
            try {
              await proc.dispose()
            } catch {}
          }
        }
      } catch {}
    }
  }

  private untrackWarmedIdle(sessionID: string): void {
    const idx = this.warmedIdleSessions.indexOf(sessionID)
    if (idx !== -1) this.warmedIdleSessions.splice(idx, 1)
  }

  getState(sessionID: string): SessionPublicState {
    const s = this.sessions.get(sessionID)
    return {
      sessionID,
      mode: s?.mode ?? "auto",
      codeModeEnabled: s?.codeModeEnabled ?? true,
      starting: Boolean(s?.startLock),
      acpSessionId: s?.acpSessionId ?? null,
      connected: Boolean(s?.proc && !s.proc.isClosed && s.acpSessionId),
      busy: Boolean(s?.activeTurn),
      modelCount: this.catalog.length,
      relayedToolCount: s?.contextSnapshot?.mcpDescriptors.length ?? 0,
      lastError: s?.lastError ?? null,
      cooldownUntil: this.activeCooldownForSession(s)?.until ?? null,
    }
  }

  async setMode(sessionID: string, mode: AcpMode): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID)
    s.mode = mode
    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.setMode(s.acpSessionId, this.agyMode(mode))
        s.lastModeApplied = mode
      } catch (err) {
        s.lastError = err instanceof Error ? err.message : String(err)
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async setCodeMode(sessionID: string, codeModeEnabled: boolean): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID)
    s.codeModeEnabled = codeModeEnabled
    if (s.contextSnapshot) {
      const { mcpDescriptors, mcpSafeToOriginal } = codeModeEnabled
        ? buildDescriptors(s.contextSnapshot.tools, false)
        : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() }
      s.contextSnapshot = {
        ...s.contextSnapshot,
        mcpDescriptors,
        mcpSafeToOriginal,
      }
    }
    // Reset ACP session so agy re-fetches MCP tools/list cleanly on next turn
    await this.resetSession(sessionID)
    return this.getState(sessionID)
  }

  async resetSession(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID)
    if (s) {
      // Publish a completion barrier BEFORE doing anything async: joiners in
      // ensureAcpSession (and its stale-start retry) await this lock, so a
      // replacement session never reads storage or spawns until our cleanup —
      // including runStorageRemove below — has fully finished.
      let releaseReset!: () => void
      const resetGate = new Promise<void>((r) => {
        releaseReset = r
      })
      const prevReset = s.resetLock
      s.resetLock = resetGate
      // A torn-down session is idle-warmed no longer; drop it so stale
      // entries can't inflate the cap or get evicted later.
      this.untrackWarmedIdle(sessionID)
      try {
        if (prevReset) {
          try {
            await prevReset
          } catch {}
        }
        // Invalidate any in-flight ensureAcpSession start, then wait for it to
        // settle so it cannot install a stale proc after we clean up.
        // Note: a foreground turn already awaiting ensureAcpSession transparently
        // retries after this reset and installs with the current mode (seamless
        // setCodeMode handoff) — that post-reset install is by design. Background
        // warms never retry, so a user reset during a pure warm stays torn down.
        s.startGeneration++
        const inFlight = s.startLock
        if (inFlight) {
          try {
            await inFlight
          } catch {}
        }
        await this.handleInterrupt(sessionID, "Session reset by user")
        if (s.proc) {
          const proc = s.proc
          const acpSid = s.acpSessionId
          this.intentionallyDisposed.add(proc)
          s.proc = undefined
          s.acpSessionId = undefined
          if (acpSid) await proc.closeSession(acpSid)
          await proc.dispose()
          this.activeProcs.delete(proc)
        }
        s.acpSessionId = undefined
        s.acpToolsSignature = undefined
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.lastTitleSent = undefined
        s.titleUpdating = undefined
        s.lastError = null
        s.pendingFreshHandoff = undefined
        s.pendingPreambleSessionId = undefined
        s.settlingPrompt = undefined
        s.lastContextUsed = undefined
        this.untrackWarmedIdle(sessionID)
        await this.runStorageRemove(sessionID)
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined
        releaseReset()
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async deleteSession(sessionID: string): Promise<void> {
    await this.resetSession(sessionID)
    const s = this.sessions.get(sessionID)
    if (s && !s.activeTurn && !s.startLock) {
      this.sessions.delete(sessionID)
    }
    this.notifyChanged(sessionID)
  }

  /**
   * Soft reset for model-switch handoffs: closes the old ACP session
   * server-side but KEEPS the live `agy` proc (no respawn, no re-auth).
   * The next turn creates a fresh ACP session on the same proc with the
   * current tools and restores history via the plain-text handoff.
   * Full `resetSession` (proc dispose) remains for user resets, mode flips,
   * and error recovery.
   */
  async softResetForHandoff(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID)
    if (s) {
      let releaseReset!: () => void
      const resetGate = new Promise<void>((r) => {
        releaseReset = r
      })
      const prevReset = s.resetLock
      s.resetLock = resetGate
      this.untrackWarmedIdle(sessionID)
      try {
        if (prevReset) {
          try {
            await prevReset
          } catch {}
        }
        s.startGeneration++
        const inFlight = s.startLock
        if (inFlight) {
          try {
            await inFlight
          } catch {}
        }
        await this.handleInterrupt(sessionID, "Session reset for handoff")
        const settling = s.settlingPrompt
        if (settling) {
          let settleTimer: ReturnType<typeof setTimeout> | undefined
          const hung = await Promise.race([
            settling.then(
              () => false,
              () => false,
            ),
            new Promise<true>((resolve) => {
              settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS)
            }),
          ])
          if (settleTimer) clearTimeout(settleTimer)
          if (hung) {
            const wedged = s.proc
            if (wedged && !wedged.isClosed) {
              this.intentionallyDisposed.add(wedged)
              this.activeProcs.delete(wedged)
              try {
                await wedged.dispose()
              } catch {}
            } else if (wedged) {
              this.activeProcs.delete(wedged)
            }
            s.proc = undefined
            s.acpSessionId = undefined
            if (s.settlingPrompt === settling) s.settlingPrompt = undefined
          }
        }
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          try {
            await s.proc.closeSession(s.acpSessionId)
          } catch {}
        }
        s.acpSessionId = undefined
        s.acpToolsSignature = undefined
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.lastTitleSent = undefined
        s.titleUpdating = undefined
        s.lastError = null
        s.pendingFreshHandoff = undefined
        s.pendingPreambleSessionId = undefined
        s.settlingPrompt = undefined
        s.lastContextUsed = undefined
        this.untrackWarmedIdle(sessionID)
        await this.runStorageRemove(sessionID)
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined
        releaseReset!()
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async handleInterrupt(sessionID: string, reason = "Cancelled"): Promise<void> {
    const s = this.sessions.get(sessionID)
    if (!s?.activeTurn) return
    const turn = s.activeTurn
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    // NOTE: do NOT detach the controller here — finishControllerWithError
    // detaches it itself after enqueueing the error + close. Detaching first
    // would orphan the stream: the error would sit in bufferedParts and any
    // reader would hang forever on a never-closing stream.
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: reason }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.cancel(s.acpSessionId)
      } catch {}
    }
    this.finishControllerWithError(turn, new Error(reason))
    s.activeTurn = undefined
    this.notifyChanged(sessionID)
  }

  private finishTurnCleanStop(
    s: BridgeSession,
    turn: ActiveTurn,
    text: string,
    rawFinish: string,
    local = false,
    textIdOverride?: string,
  ): void {
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)
    const textId = textIdOverride ?? `t_${++turn.partSeq}`
    const meta = local
      ? { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
      : { providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } } }
    this.emitPart(turn, {
      type: "text-start",
      id: textId,
      ...meta,
    })
    this.emitPart(turn, {
      type: "text-delta",
      id: textId,
      delta: text,
    })
    this.emitPart(turn, {
      type: "text-end",
      id: textId,
      ...meta,
    })
    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified: "stop", raw: rawFinish },
      usage: buildUsage(turn.promptResult?.usage, s.lastContextUsed),
      ...meta,
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    if (s.activeTurn === turn) {
      s.activeTurn = undefined
    }
  }

  async disposeAll(): Promise<void> {
    this.disposed = true
    // Let an in-flight spare warm settle, then dispose it so zero orphan procs leak.
    const warmLock = this.warmSpareLock
    if (warmLock) {
      try {
        await warmLock
      } catch {}
    }
    const spare = this.warmSpare
    if (spare) {
      this.warmSpare = undefined
      this.intentionallyDisposed.add(spare.proc)
      this.activeProcs.delete(spare.proc)
      try {
        await spare.proc.dispose()
      } catch {}
    }
    const snapshot = [...this.sessions.values()]
    for (const s of snapshot) {
      if (s.activeTurn) {
        this.finishTurnCleanStop(
          s,
          s.activeTurn,
          "Plugin reloaded (e.g. file saved during development) — agy sessions were torn down. Send a new message to continue; history restores via text handoff.",
          "plugin_unloaded",
          true,
        )
      }
    }
    const disposeJobs: Promise<void>[] = []
    for (const s of snapshot) {
      if (s.proc) {
        const proc = s.proc
        const acpSid = s.acpSessionId
        this.intentionallyDisposed.add(proc)
        s.proc = undefined
        s.acpSessionId = undefined
        if (!proc.isClosed && acpSid) {
          try {
            proc.notifyCancel(acpSid)
          } catch {}
        }
        this.activeProcs.delete(proc)
        disposeJobs.push(
          (async () => {
            try {
              await proc.dispose()
            } catch {}
          })(),
        )
      }
    }
    await Promise.allSettled(disposeJobs)
    const remaining = [...this.activeProcs]
    await Promise.allSettled(
      remaining.map(async (proc) => {
        this.intentionallyDisposed.add(proc)
        try {
          await proc.dispose()
        } catch {}
      }),
    )
    this.activeProcs.clear()
    this.sessions.clear()
    this.warmedIdleSessions.length = 0
    try {
      await this.mcpRelay.stop()
    } catch {}
  }

  private notifyChanged(sessionID: string): void {
    try {
      this.onStateChanged?.(sessionID)
    } catch {}
  }

  private async runStorageGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(this.ctx.storage.get(`${STORAGE_KEY_PREFIX}${sessionID}`))
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  private async runStorageSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${STORAGE_KEY_PREFIX}${sessionID}`, acpSessionId),
      )
    } catch {}
    // Multi-account: remember which account owns the stored ACP session id,
    // so a reload never resumes it under another account's conversation store.
    const accountId = this.sessions.get(sessionID)?.procAccountId
    if (this.accountsConfig.accounts.length > 1 && accountId) {
      try {
        await Effect.runPromise(
          this.ctx.storage.set(`${ACCOUNT_STORAGE_KEY_PREFIX}${sessionID}`, accountId),
        )
      } catch {}
    }
  }

  private async runStoredAccountGet(sessionID: string): Promise<string | undefined> {
    if (this.accountsConfig.accounts.length < 2) return undefined
    try {
      const val = await Effect.runPromise(this.ctx.storage.get(`${ACCOUNT_STORAGE_KEY_PREFIX}${sessionID}`))
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  /** After a reload, put the session back on the account its stored ACP session belongs to. */
  private async restoreSessionAccount(s: BridgeSession): Promise<void> {
    if (this.accountsConfig.accounts.length < 2) return
    if (s.accountId || s.proc || s.acpSessionId) return
    const stored = await this.runStoredAccountGet(s.sessionID)
    if (stored && this.accountById(stored) && !s.accountId) s.accountId = stored
  }

  private async runStorageRemove(sessionID: string): Promise<void> {
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
    if (this.accountsConfig.accounts.length > 1) {
      try {
        await Effect.runPromise(this.ctx.storage.remove(`${ACCOUNT_STORAGE_KEY_PREFIX}${sessionID}`))
      } catch {}
    }
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
  }

  private async runPreambleDeliveredGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(
        this.ctx.storage.get(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`),
      )
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  private async runPreambleDeliveredSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`, acpSessionId),
      )
    } catch {}
  }

  private async ensureAcpSession(
    s: BridgeSession,
    opts?: { readonly retryOnStale?: boolean; readonly markFreshHandoff?: boolean },
  ): Promise<{ proc: AcpProcess; acpSessionId: string; freshSession: boolean }> {
    if (this.disposed) throw new PluginDisposedError()
    // Join in-flight work instead of fanning out: every waiter that survives a
    // superseded lock re-reads state, so only one spawner ever exists and no
    // orphan procs are left behind. Each continue follows a settled await, so
    // the loop always terminates (return or single-spawner break).
    for (;;) {
      if (this.disposed) throw new PluginDisposedError()
      // A reset in progress tears down proc + storage; wait for its completion
      // barrier before reading storage or spawning a replacement.
      const reset = s.resetLock
      if (reset) {
        try {
          await reset
        } catch {}
        continue
      }
      const lock = s.startLock
      if (lock) {
        try {
          await lock
        } catch (err) {
          if (!(err instanceof StaleAcpStartError)) throw err
        }
        continue
      }
      if (s.proc && !s.proc.isClosed && s.acpSessionId) {
        // `agy acp` caches `tools/list` per acpSessionId: if the live snapshot
        // now serves a different tool set than the session was created with
        // (warmed empty list, or mid-session tool/agent change), refresh the
        // ACP session on the SAME proc (no extra spawn) with the correct tools.
        // freshSession=true arms the plain-text handoff so history is preserved.
        if (s.acpToolsSignature !== undefined && s.acpToolsSignature !== acpToolsSignatureFor(s, this.directGateway)) {
          const proc = s.proc
          const staleId = s.acpSessionId
          try {
            if (s.codeModeEnabled) {
              await this.mcpRelay.start()
            }
          } catch {}
          let relayUrl = ""
          try {
            relayUrl = s.codeModeEnabled ? this.mcpRelay.urlForSession(s.sessionID) : ""
          } catch {}
          const mcpServers = s.codeModeEnabled
            ? [
                {
                  type: "http" as const,
                  name: "oc",
                  url: relayUrl,
                  headers: this.mcpRelay.authHeaders(),
                },
              ]
            : []
          try {
            if (!proc.isClosed && staleId) {
              await proc.closeSession(staleId).catch(() => {})
            }
            const res = await proc.newSession({ cwd: s.cwd, mcpServers })
            if (!res?.sessionId) throw new Error("empty sessionId from refreshed ACP session")
            s.acpSessionId = String(res.sessionId)
            s.pendingPreambleSessionId = s.acpSessionId
            s.acpToolsSignature = acpToolsSignatureFor(s, this.directGateway)
            s.lastModelId = undefined
            s.lastModeApplied = undefined
            s.lastError = null
            if (s.mode !== "default" || this.bypassPermissions) {
              await proc.setMode(s.acpSessionId, this.agyMode(s.mode)).catch(() => {})
              s.lastModeApplied = s.mode
            }
            await this.runStorageSet(s.sessionID, s.acpSessionId)
            this.notifyChanged(s.sessionID)
            return { proc, acpSessionId: s.acpSessionId, freshSession: true }
          } catch {
            // Refresh failed: drop the stale id so the full start path below
            // spawns cleanly instead of reusing a broken session.
            s.acpSessionId = undefined
            s.acpToolsSignature = undefined
            s.lastModelId = undefined
            s.lastModeApplied = undefined
          }
        } else {
          return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession: false }
        }
      }
      break
    }
    if (this.disposed) throw new PluginDisposedError()

    // Capture the mode/generation up front: a concurrent setCodeMode() /
    // resetSession() invalidates this start before it installs s.proc.
    const startCodeMode = s.codeModeEnabled
    const startGeneration = s.startGeneration
    // Re-checked after every await below: an invalidation landing mid-start
    // must abort before any further side effects (spawn, storage read, resume,
    // session/new), not just before install.
    const throwIfStale = () => {
      if (s.startGeneration !== startGeneration || s.codeModeEnabled !== startCodeMode) {
        throw new StaleAcpStartError()
      }
    }
    let freshSession = false
    // Boxed so the adoption below survives analysis: assignments made inside
    // the start closure are invisible to outer control-flow narrowing, which
    // would otherwise shrink a plain `let` to its `undefined` initializer.
    const adoption: { winner?: { proc: AcpProcess; acpSessionId: string } } = {}
    const startPromise = (async () => {
      try {
        const info = await Effect.runPromise(
          this.ctx.session.get({ sessionID: s.sessionID as any }),
        )
        const dir = (info as any)?.location?.directory ?? (info as any)?.directory
        if (typeof dir === "string" && dir.length > 0) {
          s.cwd = dir
        }
      } catch {}

      if (this.disposed) throw new PluginDisposedError()
      const codeModeEnabled = s.codeModeEnabled
      let relayUrl = ""
      if (codeModeEnabled) {
        await this.mcpRelay.start()
        if (this.disposed) throw new PluginDisposedError()
        relayUrl = this.mcpRelay.urlForSession(s.sessionID)
      }
      if (this.disposed) throw new PluginDisposedError()
      throwIfStale()

      let disposedByBridge = false
      // Reuse the session's live proc when it survived a soft handoff reset
      // (no respawn/re-auth: MCP servers attach per session/new). Otherwise
      // claim a pre-warmed spare when it matches this session's cwd (already
      // initialize()d + authenticate()d, mode-agnostic). Otherwise spawn fresh.
      let proc: AcpProcess
      let claimedSpare = false
      let reusedLiveProc = false
      const spare = this.warmSpare
      if (!this.accountById(s.accountId)) {
        s.accountId = this.spawnAccountId(s.lastModelId ? quotaBucketForModel(s.lastModelId) : undefined)
      }
      const spawnAccountId = s.accountId!
      if (s.proc && !s.proc.isClosed && (s.procAccountId ?? spawnAccountId) === spawnAccountId) {
        proc = s.proc
        reusedLiveProc = true
      } else if (
        spare &&
        !spare.proc.isClosed &&
        spare.cwd === s.cwd &&
        !spare.holder.owner &&
        spare.accountId === spawnAccountId
      ) {
        this.warmSpare = undefined
        spare.holder.owner = s
        proc = spare.proc
        claimedSpare = true
      } else {
        proc = this.createProcFn({
          cwd: s.cwd,
          dangerouslySkipPermissions: this.bypassPermissions,
          ...this.procAccountOptions(spawnAccountId),
          onUpdate: (_sid, update) => this.handleAcpUpdate(s, update),
          onPermissionRequest: (params) => this.handlePermissionRequest(s, params),
          onElicitation: (params) => this.handleElicitation(s, params),
          onExit: (code, signal, tail) => {
            this.handleProcExit(s, proc, code, signal, tail, disposedByBridge)
          },
        })
      }
      this.activeProcs.add(proc)

      try {
        if (!claimedSpare && !reusedLiveProc) {
          await proc.initialize()
          if (this.disposed) throw new PluginDisposedError()
          // Explicit ACP auth: gemini-api-key when GEMINI_API_KEY is set,
          // else ANTIGRAVITY_ACP_AUTH_METHOD override, else oauth-personal.
          // Benign already-authenticated errors are ignored so cached/env auth works.
          try {
            await proc.authenticate()
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err)
            if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
          }
        }
        if (this.disposed) throw new PluginDisposedError()
        // Unbounded waits above (initialize/authenticate, possibly gated for a
        // long time): re-check before touching storage or the ACP session.
        throwIfStale()
        // Code Mode by default: attaches only the single 'oc' Code Mode MCP server.
        // Pure ACP opt-out uses zero bridged MCPs, 100% native agy acp.
        const mcpServers = codeModeEnabled
          ? [
              {
                type: "http" as const,
                name: "oc",
                url: relayUrl,
                headers: this.mcpRelay.authHeaders(),
              },
            ]
          : []

        let storedId = s.acpSessionId ?? (await this.runStorageGet(s.sessionID))
        // Multi-account: a stored id from another account cannot be resumed
        // here; start fresh and restore history through the text handoff.
        let droppedForeignId = false
        if (storedId && !s.acpSessionId) {
          const owner = await this.runStoredAccountGet(s.sessionID)
          if (owner && owner !== spawnAccountId) {
            storedId = undefined
            droppedForeignId = true
          }
        }
        if (s.startGeneration !== startGeneration) throw new StaleAcpStartError()
        if (this.disposed) throw new PluginDisposedError()
        let res: any
        let resumedSessionId: string | undefined
        if (storedId) {
          try {
            res = await proc.resumeSession({
              sessionId: storedId,
              cwd: s.cwd,
              mcpServers,
            })
            // ACP allows session/resume to succeed with `{}` without echoing the sessionId.
            if (res && typeof res === "object" && !Array.isArray(res)) {
              resumedSessionId =
                typeof res.sessionId === "string" && res.sessionId.length > 0 ? res.sessionId : storedId
            }
          } catch (err) {
            if (s.startGeneration === startGeneration && !mayFallBackToNewSession(err)) throw new AcpResumeFailedError(err)
            res = undefined
          }
          if (s.startGeneration !== startGeneration) throw new StaleAcpStartError()
        }

        if (this.disposed) throw new PluginDisposedError()
        if (!resumedSessionId) {
          freshSession = true
          res = await proc.newSession({
            cwd: s.cwd,
            mcpServers,
          })
        }

        const deliveredPreambleId = freshSession
          ? undefined
          : await this.runPreambleDeliveredGet(s.sessionID)
        if (this.disposed) throw new PluginDisposedError()
        // Mode flipped (or session reset) while this start was in flight:
        // let the catch block dispose the stale proc without installing it.
        throwIfStale()
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          // Lost a concurrent-start race after the entry check (defense in
          // depth — the join loop above normally prevents this): dispose our
          // just-created proc and adopt the winner instead of orphaning it.
          disposedByBridge = true
          this.activeProcs.delete(proc)
          await proc.dispose()
          adoption.winner = { proc: s.proc, acpSessionId: s.acpSessionId }
          return
        }
        s.proc = proc
        s.procAccountId = spawnAccountId
        s.acpSessionId = resumedSessionId ?? String(res.sessionId)
        if (!freshSession && deliveredPreambleId === undefined) {
          // Pre-upgrade resume: sessions stored before the preamble marker
          // existed have an id but no marker, and already own history — treat
          // the preamble as delivered instead of injecting it mid-conversation.
          s.pendingPreambleSessionId = undefined
          await this.runPreambleDeliveredSet(s.sessionID, s.acpSessionId)
        } else {
          s.pendingPreambleSessionId =
            freshSession || deliveredPreambleId !== s.acpSessionId ? s.acpSessionId : undefined
        }
        s.acpToolsSignature = acpToolsSignatureFor(s, this.directGateway)
        s.lastError = null
        // A warm-driven fresh *replacement* (a stored id existed but resume
        // failed) owns no server-side history: arm the text-handoff restore
        // consumed by the first real turn. Persisting is deferred until that
        // first turn consumes `pendingFreshHandoff` (see doStream): a bridge
        // restart before turn 1 then still resumes the prior id, fails resume,
        // and re-arms the handoff instead of silently adopting an empty fresh
        // session with the flag lost. Brand-new warms (no prior stored id)
        // persist immediately so LRU eviction keeps a resumable id.
        if (freshSession && opts?.markFreshHandoff && (storedId || droppedForeignId)) {
          s.pendingFreshHandoff = true
        } else {
          await this.runStorageSet(s.sessionID, s.acpSessionId)
        }

        if (hasLiveModelCatalog(res)) {
          const live = normalizeCatalog(buildModelCatalog(res))
          if (live.length > 0 && catalogSignature(live) !== catalogSignature(this.catalog)) {
            const updatedAt = Date.now()
            this.catalog = live
            sharedCatalog = live
            sharedCatalogUpdatedAt = updatedAt
            void this.persistCatalog(live, updatedAt)
            if (!this.disposed) {
              this.onCatalogChanged?.()
            }
          }
        }

        if (s.mode !== "default" || this.bypassPermissions) {
          await proc.setMode(s.acpSessionId, this.agyMode(s.mode)).catch(() => {})
          s.lastModeApplied = s.mode
        }
        if (this.disposed) throw new PluginDisposedError()
      } catch (err) {
        disposedByBridge = true
        this.activeProcs.delete(proc)
        this.intentionallyDisposed.add(proc)
        if (s.proc === proc) {
          s.proc = undefined
          s.acpSessionId = undefined
          s.acpToolsSignature = undefined
        }
        await proc.dispose()
        throw err
      }
    })()

    s.startLock = startPromise.finally(() => {
      s.startLock = undefined
    })
    try {
      await s.startLock
    } catch (err) {
      // Our own start was superseded mid-flight (mode flip / reset): the stale
      // proc was already disposed without being installed. Foreground turns
      // retry once with the current mode (each retry needs a fresh
      // invalidation, so no loop); background warms stay quiet so a reset
      // really tears down instead of eagerly reinstalling behind it.
      if (err instanceof StaleAcpStartError && !this.disposed) {
        if (opts?.retryOnStale === false) throw err
        return this.ensureAcpSession(s, opts)
      }
      throw err
    }
    // Adopted a concurrent winner that installed while we were in flight
    // (defense-in-depth; the join loop above normally prevents this).
    const winner = adoption.winner
    if (winner) {
      if (this.disposed) throw new PluginDisposedError()
      this.notifyChanged(s.sessionID)
      return { proc: winner.proc, acpSessionId: winner.acpSessionId, freshSession: false }
    }
    if (this.disposed || !s.proc || !s.acpSessionId) {
      throw new PluginDisposedError()
    }
    this.notifyChanged(s.sessionID)
    return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession }
  }

  private handleProcExit(
    s: BridgeSession,
    proc: AcpProcess,
    code: number | null,
    signal: NodeJS.Signals | null,
    tail: string,
    disposedByBridge = false,
  ): void {
    this.activeProcs.delete(proc)
    this.untrackWarmedIdle(s.sessionID)
    if (
      disposedByBridge ||
      this.disposed ||
      this.intentionallyDisposed.has(proc) ||
      (s.proc && s.proc !== proc)
    ) {
      return
    }
    s.lastError = `agy acp exited (code=${code}, signal=${signal})${tail ? `: ${tail.split("\n").at(-1)}` : ""}`
    s.acpSessionId = undefined
    s.acpToolsSignature = undefined
    s.lastModelId = undefined
    s.lastModeApplied = undefined
    s.settlingPrompt = undefined
    s.pendingFreshHandoff = undefined
    if (s.activeTurn) {
      const turn = s.activeTurn
      if (turn.flushTimer) {
        clearTimeout(turn.flushTimer)
        turn.flushTimer = undefined
      }
      this.finishControllerWithError(
        turn,
        new Error(s.lastError),
      )
      for (const c of turn.pendingMcpCalls.values()) {
        if (!c.resolved) {
          c.resolved = true
          try {
            c.abortCleanup?.()
          } catch {}
          c.abortCleanup = undefined
          c.resolve({ content: [{ type: "text", text: "ACP process exited" }], isError: true })
        } else {
          try {
            c.abortCleanup?.()
          } catch {}
          c.abortCleanup = undefined
        }
      }
      turn.pendingMcpCalls.clear()
      turn.dispatchedCallIds.clear()
      turn.bufferedParts.length = 0
      s.activeTurn = undefined
    }
    if (s.proc === proc) s.proc = undefined
    this.notifyChanged(s.sessionID)
  }

  private async handlePermissionRequest(
    s: BridgeSession,
    params: AcpPermissionRequestParams,
  ): Promise<AcpPermissionOutcome> {
    const opts = params.options ?? []
    const allowOpt =
      opts.find(
        (o) =>
          o.kind === "allow_once" ||
          o.kind === "allow_always" ||
          o.optionId.includes("allow"),
      ) ?? opts[0]
    const denyOpt = opts.find(
      (o) => o.kind === "reject_once" || o.kind === "reject_always" || o.optionId.includes("deny"),
    )

    const toolName = String(params.toolCall?.name ?? params.toolCall?.kind ?? "unknown")
    // Always allow the internal MCP relay inside ACP: OpenCode itself enforces real permissions when running the tool!
    if (isOcRelayToolCall(toolName, (params.toolCall as any)?.rawInput ?? (params.toolCall as any)?.args)) {
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    }

    if (s.mode === "auto" || this.bypassPermissions) {
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    }

    const title = String(params.toolCall?.title ?? toolName)
    const resources: string[] = []
    if (Array.isArray(params.toolCall?.locations)) {
      for (const loc of params.toolCall.locations) {
        if (loc?.path) resources.push(loc.path)
      }
    }
    if (resources.length === 0) resources.push(title)

    try {
      await Effect.runPromise(
        this.ctx.permission.assert({
          sessionID: s.sessionID as any,
          agent: (s.contextSnapshot?.agent ?? "build") as any,
          action: `antigravity.${params.toolCall?.kind ?? toolName}`,
          resources,
          metadata: {
            tool: toolName,
            title,
            rawInput: params.toolCall?.rawInput,
          },
        }),
      )
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    } catch {
      return denyOpt
        ? { outcome: "selected", optionId: denyOpt.optionId }
        : { outcome: "cancelled" }
    }
  }

  private async handleElicitation(
    s: BridgeSession,
    params: AcpElicitationRequestParams,
  ): Promise<AcpElicitationResponse> {
    let bridged
    try {
      bridged = elicitationToQuestions(params)
    } catch (err) {
      this.diag(s, "question bridge: failed to translate elicitation", err)
      return { action: "cancel" }
    }
    if (!bridged) {
      this.diag(s, "question bridge: declined unsupported elicitation form", undefined, {
        mode: params.mode,
      })
      return { action: "decline" }
    }
    const answers = await this.askOpenCodeQuestions(s, bridged.questions, params.toolCallId)
    if (!answers) {
      this.diag(s, "question bridge: question cancelled or unavailable")
      return { action: "cancel" }
    }
    const content = bridged.respond(answers)
    if (!content) {
      this.diag(s, "question bridge: no answers, cancelling elicitation")
      return { action: "cancel" }
    }
    return { action: "accept", content }
  }

  /** Non-fatal diagnostic for the question bridge; never surfaces as an error. */
  private diag(
    s: BridgeSession,
    message: string,
    err?: unknown,
    meta?: Record<string, unknown>,
  ): void {
    const detail = err instanceof Error ? err.message : err === undefined ? undefined : String(err)
    try {
      console.warn(
        `[antigravity-acp:${s.sessionID}] ${message}${detail ? ` (${detail})` : ""}`,
        meta ?? "",
      )
    } catch {}
  }

  /**
   * Asks through OpenCode's native `question` tool by emitting a tool call in
   * the active turn, like a relayed MCP call. Resolves with one answer list per
   * question, or `undefined` when the question is unavailable or dismissed.
   */
  private async askOpenCodeQuestions(
    s: BridgeSession,
    questions: readonly OpenCodeQuestion[],
    toolCallIdHint?: string,
  ): Promise<Array<string[] | undefined> | undefined> {
    const turn = s.activeTurn
    if (!turn || !s.contextSnapshot?.tools[OPENCODE_QUESTION_TOOL]) {
      this.diag(s, "question bridge: OpenCode question tool unavailable")
      return undefined
    }
    const nativeToolCallId = this.findNativeQuestionCall(turn, questions, toolCallIdHint)
    if (!nativeToolCallId) {
      this.diag(s, "question bridge: could not identify agy's ask_question call", undefined, {
        openNativeTools: [...turn.activeNativeTools.keys()].length,
      })
    }

    const toolCallId = `oc_question_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`
    const result = await new Promise<McpCallToolResult>((resolve) => {
      turn.pendingMcpCalls.set(toolCallId, {
        toolCallId,
        mcpName: OPENCODE_QUESTION_TOOL,
        openCodeToolName: OPENCODE_QUESTION_TOOL,
        args: { questions },
        emittedToOpenCode: false,
        resolved: false,
        resolve,
        userQuestion: true,
        nativeToolCallId,
        bypassNativeTools: nativeToolCallId === undefined,
      })
      this.scheduleFlushToolCalls(s, turn)
    })
    if (result.isError) return undefined
    const parsed = parseQuestionToolAnswers(result.content.map((c) => c.text).join("\n"), questions)
    if (!parsed) this.diag(s, "question bridge: could not parse OpenCode answers")
    return parsed
  }

  /**
   * Identifies agy's open ask_question call: the ACP-provided tool call ID,
   * else the open call whose title/name/input names the question or the
   * ask_question tool. Never guesses an unrelated tool: settling the wrong
   * call would fabricate its result and drop its real output.
   */
  private findNativeQuestionCall(
    turn: ActiveTurn,
    questions: readonly OpenCodeQuestion[],
    hint?: string,
  ): string | undefined {
    if (hint && turn.activeNativeTools.has(hint)) return hint
    const open = [...turn.activeNativeTools.keys()]
    const firstQuestion = questions[0]?.question
    if (firstQuestion) {
      const byText = open.find((id) => turn.nativeToolText?.get(id)?.includes(firstQuestion))
      if (byText) return byText
    }
    return open.find((id) => /ask_question/i.test(turn.nativeToolText?.get(id) ?? ""))
  }

  private async handleIncomingMcpCall(
    sessionID: string,
    mcpToolName: string,
    args: unknown,
    signal: AbortSignal,
  ): Promise<McpCallToolResult> {
    const s = this.sessions.get(sessionID)
    const turn = s?.activeTurn
    if (!s || !turn || turn.promptSettled) {
      return {
        content: [{ type: "text", text: "No active Antigravity turn to execute OpenCode tool." }],
        isError: true,
      }
    }

    const openCodeToolName = s.contextSnapshot?.mcpSafeToOriginal.get(mcpToolName) ?? mcpToolName
    const toolCallId = `oc_relay_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`

    return new Promise<McpCallToolResult>((resolve) => {
      const entry: PendingMcpCall = {
        toolCallId,
        mcpName: mcpToolName,
        openCodeToolName,
        args,
        emittedToOpenCode: false,
        resolved: false,
        resolve,
      }
      turn.pendingMcpCalls.set(toolCallId, entry)

      const onAbort = () => {
        if (!entry.resolved) {
          entry.resolved = true
          entry.abortCleanup = undefined
          turn.pendingMcpCalls.delete(toolCallId)
          resolve({
            content: [{ type: "text", text: "MCP tool call aborted by ACP host." }],
            isError: true,
          })
        }
      }
      signal.addEventListener("abort", onAbort, { once: true })
      entry.abortCleanup = () => signal.removeEventListener("abort", onAbort)

      this.scheduleFlushToolCalls(s, turn)
    })
  }

  private scheduleFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) clearTimeout(turn.flushTimer)
    turn.flushTimer = setTimeout(() => {
      turn.flushTimer = undefined
      this.tryFlushToolCalls(s, turn)
    }, 60)
  }

  private tryFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (!turn.controller) return
    const unsent = [...turn.pendingMcpCalls.values()].filter(
      (c) => !c.emittedToOpenCode && (!turn.promptSettled || c.userQuestion),
    )
    if (unsent.length === 0) return

    // agy's own ask_question call stays open until it is answered, so close
    // just that call here (only when it was positively identified); its later
    // updates are ignored. Text blocks close before the tool-result, matching
    // the rest of this file's ordering.
    const settleIds = new Set<string>()
    for (const call of unsent) {
      if (call.nativeToolCallId) settleIds.add(call.nativeToolCallId)
    }
    const bypass = unsent.some((c) => c.bypassNativeTools)
    if (settleIds.size > 0) {
      this.closeOpenBlocks(turn)
      for (const id of settleIds) this.settleNativeToolForUserInput(turn, id)
    }
    // Remaining open native tools block the normal flush. A question with no
    // identifiable native call may still ask the user, so it is not dropped.
    // agy's `call_mcp_tool` wrappers around relayed calls never block: they
    // finish only after the relayed call they wrap has been answered.
    const blockingNativeTools = [...turn.activeNativeTools.keys()].filter((id) => !turn.relayWrapperIds?.has(id))
    if (blockingNativeTools.length > 0 && !bypass) return
    if (settleIds.size === 0) this.closeOpenBlocks(turn)

    for (const call of unsent) {
      call.emittedToOpenCode = true
      turn.dispatchedCallIds.add(call.toolCallId)
      const jsonInput = JSON.stringify(call.args ?? {})
      this.emitPart(turn, {
        type: "tool-input-start",
        id: call.toolCallId,
        toolName: call.openCodeToolName,
        providerExecuted: false,
      })
      this.emitPart(turn, {
        type: "tool-input-delta",
        id: call.toolCallId,
        delta: jsonInput,
      })
      this.emitPart(turn, {
        type: "tool-input-end",
        id: call.toolCallId,
      })
      this.emitPart(turn, {
        type: "tool-call",
        toolCallId: call.toolCallId,
        toolName: call.openCodeToolName,
        input: jsonInput,
        providerExecuted: false,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }

    const finishReason: LanguageModelV3FinishReason = {
      unified: "tool-calls",
      raw: "tool_calls",
    }
    this.emitPart(turn, {
      type: "finish",
      finishReason,
      usage: buildUsage(),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
  }

  private detachController(turn: ActiveTurn): ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined {
    const ctrl = turn.controller
    turn.controller = undefined
    const cleanup = turn.controllerCleanup
    turn.controllerCleanup = undefined
    cleanup?.()
    return ctrl
  }

  private createBoundStream(
    s: BridgeSession,
    turn: ActiveTurn,
    abortSignal: AbortSignal | undefined,
    onStart: (controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>) => void,
  ): ReadableStream<LanguageModelV3StreamPart> {
    let stepController: ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        stepController = controller
        turn.controller = controller
        if (abortSignal) {
          const onAbort = () => {
            if (turn.controller === stepController) {
              void this.handleInterrupt(s.sessionID, "Aborted")
            }
          }
          if (abortSignal.aborted) {
            onAbort()
          } else {
            abortSignal.addEventListener("abort", onAbort, { once: true })
            turn.controllerCleanup = () => abortSignal.removeEventListener("abort", onAbort)
          }
        }
        controller.enqueue({ type: "stream-start", warnings: [] })
        onStart(controller)
      },
      cancel: () => {
        if (turn.controller === stepController) {
          void this.handleInterrupt(s.sessionID, "Stream cancelled")
        }
      },
    })
  }

  private emitPart(turn: ActiveTurn, part: LanguageModelV3StreamPart): void {
    if (part.type !== "stream-start" && part.type !== "finish" && part.type !== "response-metadata") {
      turn.hasContent = true
    }
    if (turn.controller) {
      try {
        turn.controller.enqueue(part)
        return
      } catch {}
    }
    turn.bufferedParts.push(part)
  }

  private closeOpenBlocks(turn: ActiveTurn): void {
    if (turn.openReasoningId) {
      const id = turn.openReasoningId
      turn.openReasoningId = undefined
      this.emitPart(turn, {
        type: "reasoning-end",
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    if (turn.openTextId) {
      const id = turn.openTextId
      turn.openTextId = undefined
      this.emitPart(turn, {
        type: "text-end",
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
  }

  private finishControllerWithError(turn: ActiveTurn, error: Error): void {
    const ctrl = this.detachController(turn)
    if (!ctrl) {
      turn.bufferedParts.push({ type: "error", error })
      return
    }
    try {
      ctrl.enqueue({ type: "error", error })
      ctrl.close()
    } catch {}
  }

  private handleAcpUpdate(s: BridgeSession, update: AcpSessionUpdate): void {
    const kind = update.sessionUpdate
    if (kind === "session_info_update" && typeof update.title === "string" && update.title.trim()) {
      const title = update.title.trim()
      if (s.lastTitleSent !== title && !s.titleUpdating) {
        // Only replace OpenCode's placeholder title, never one the user set, and remember the
        // suggestion only once the update succeeded so a failed update can be retried.
        s.titleUpdating = true
        Effect.runFork(
          Effect.suspend(() => this.ctx.session.get({ sessionID: s.sessionID as any })).pipe(
            Effect.flatMap((info) => {
              if (!info || typeof info !== "object" || !isDefaultSessionTitle((info as any).title)) {
                return Effect.void
              }
              return this.ctx.session.update({ sessionID: s.sessionID as any, title }).pipe(
                Effect.tap(() =>
                  Effect.sync(() => {
                    s.lastTitleSent = title
                  }),
                ),
              )
            }),
            Effect.catchCause(() => Effect.void),
            Effect.ensuring(
              Effect.sync(() => {
                s.titleUpdating = false
              }),
            ),
          ),
        )
      }
      return
    }

    if (kind === "usage_update") {
      if (typeof update.used === "number" && Number.isFinite(update.used) && update.used >= 0) {
        s.lastContextUsed = update.used
      }
      return
    }

    const turn = s.activeTurn
    if (!turn || turn.abortedOnApiError) return

    if (kind === "agent_thought_chunk") {
      const text = (update.content as any)?.text
      if (typeof text !== "string" || text.length === 0) return
      if (turn.openTextId) {
        const tid = turn.openTextId
        turn.openTextId = undefined
        this.emitPart(turn, {
          type: "text-end",
          id: tid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      if (!turn.openReasoningId) {
        turn.openReasoningId = `r_${++turn.partSeq}`
        this.emitPart(turn, {
          type: "reasoning-start",
          id: turn.openReasoningId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      this.emitPart(turn, {
        type: "reasoning-delta",
        id: turn.openReasoningId,
        delta: text,
      })
      return
    }

    if (kind === "agent_message_chunk") {
      const text = (update.content as any)?.text
      if (typeof text !== "string" || text.length === 0) return

      if (API_ERROR_ABORT_PATTERN.test(text)) {
        turn.abortedOnApiError = true
        if (isGlobalBreakerError(text)) {
          // Fatal/auth-level: trip the global breaker and tear the session down.
          const rec = this.tripCircuitBreaker(text, "global")
          s.lastError = rec.reason
          void this.runStorageRemove(s.sessionID)

          const proc = s.proc
          const sid = s.acpSessionId
          s.proc = undefined
          s.acpSessionId = undefined
          s.lastModelId = undefined
          s.lastModeApplied = undefined
          s.settlingPrompt = undefined
          if (proc) {
            this.intentionallyDisposed.add(proc)
            this.activeProcs.delete(proc)
            if (!proc.isClosed) {
              if (sid) proc.notifyCancel(sid)
              proc.killImmediate()
            }
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted immediately after 1st upstream error to prevent retry loops:\n${text.trim()}`,
            "api_error_halted",
          )
        } else {
          // Model-pool quota: trip only this model's bucket and keep the live
          // session intact (proc, acpSessionId, and storage all preserved) so
          // switching to a healthy model in another pool resumes seamlessly.
          const bucket = quotaBucketForModel(s.lastModelId ?? "")
          // Multi-account: move to the next account with quota left instead of
          // tripping the pool breaker (only when every account is exhausted).
          if (s.pinnedAccountId && ACCOUNT_QUOTA_PATTERN.test(text)) {
            if (s.proc && !s.proc.isClosed && s.acpSessionId) s.proc.notifyCancel(s.acpSessionId)
            this.finishPinnedQuota(s, turn, bucket, text)
            this.notifyChanged(s.sessionID)
            return
          }
          const fromAccount = s.accountId ?? this.accountsConfig.accounts[0]!.id
          const nextAccount = this.rotateAccountOnQuota(s, bucket, text)
          if (nextAccount) {
            this.finishTurnAfterRotation(s, turn, bucket, fromAccount, nextAccount, text)
            this.notifyChanged(s.sessionID)
            return
          }
          const rec = this.tripCircuitBreaker(text, bucket)
          s.lastError = rec.reason
          if (s.proc && !s.proc.isClosed && s.acpSessionId) {
            s.proc.notifyCancel(s.acpSessionId)
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted this turn on a ${bucket} quota error (60s cooldown for ${bucket} models — other model pools are unaffected, switch models to continue immediately):\n${text.trim()}`,
            "quota_cooldown",
          )
        }
        this.notifyChanged(s.sessionID)
        return
      }

      if (turn.openReasoningId) {
        const rid = turn.openReasoningId
        turn.openReasoningId = undefined
        this.emitPart(turn, {
          type: "reasoning-end",
          id: rid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      if (!turn.openTextId) {
        turn.openTextId = `t_${++turn.partSeq}`
        this.emitPart(turn, {
          type: "text-start",
          id: turn.openTextId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      this.emitPart(turn, {
        type: "text-delta",
        id: turn.openTextId,
        delta: text,
      })
      return
    }

    if (kind === "tool_call" || kind === "tool_call_update") {
      const callId = String(update.toolCallId ?? "")
      if (!callId || turn.relayedUpdateIds.has(callId)) return

      const status = String(update.status ?? "")
      // OpenCode requires the result to use the name emitted on the call.
      let displayName = turn.activeNativeTools.get(callId)
      const updateName = String(update.name ?? update.kind ?? "tool")
      const updateInput = update.rawInput ?? update.args
      // With the direct gateway an `oc` call runs inside OpenCode and returns to
      // agy directly, so it is shown like agy's own tools instead of relayed.
      const ocCall = this.directGateway ? ocGatewayCall(updateName, updateInput) : undefined
      if (displayName !== undefined && !this.directGateway && isOcRelayToolCall(updateName, updateInput)) {
        // The wrapper was only recognisable from a later update: keep showing
        // it, but stop it from blocking the relayed call it is waiting on.
        ;(turn.relayWrapperIds ??= new Set()).add(callId)
        if (turn.pendingMcpCalls.size > 0) this.tryFlushToolCalls(s, turn)
      }
      if (displayName === undefined) {
        const name = updateName
        // Relayed MCP calls already have their own OpenCode tool parts.
        if (!this.directGateway && isOcRelayToolCall(name, updateInput)) {
          turn.relayedUpdateIds.add(callId)
          return
        }
        if (kind !== "tool_call") return

        this.closeOpenBlocks(turn)
        const rawInput = update.rawInput ?? update.args ?? {}
        const { toolName, input } = ocCall
          ? { toolName: `oc_${ocCall.tool}`, input: ocCall.input }
          : mapNativeTool(name, update.kind, rawInput)
        displayName = toolName
        turn.activeNativeTools.set(callId, displayName)
        logNativeTool(name, update.kind, rawInput, displayName)
        const jsonInput = JSON.stringify(
          toolName === "bash" && typeof update.title === "string" && update.title.trim()
            ? { ...(input as Record<string, unknown>), description: update.title }
            : input,
        )
        ;(turn.nativeToolText ??= new Map()).set(callId, `${name}\n${update.title ?? ""}\n${JSON.stringify(rawInput)}`)
        this.emitPart(turn, {
          type: "tool-input-start",
          id: callId,
          toolName: displayName,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
        this.emitPart(turn, {
          type: "tool-input-delta",
          id: callId,
          delta: jsonInput,
        })
        this.emitPart(turn, {
          type: "tool-input-end",
          id: callId,
        })
        this.emitPart(turn, {
          type: "tool-call",
          toolCallId: callId,
          toolName: displayName,
          input: jsonInput,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }

      if (status === "completed" || status === "failed" || status === "error" || status === "cancelled") {
        turn.activeNativeTools.delete(callId)
        const isError = status !== "completed"
        const resultPayload = extractToolContentText(update)
        this.emitPart(turn, {
          type: "tool-result",
          toolCallId: callId,
          toolName: displayName,
          result: (resultPayload ?? { status }) as any,
          isError,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })

        // If any relayed OpenCode tool calls were waiting for this native tool to settle, flush them now!
        if (turn.pendingMcpCalls.size > 0) {
          this.tryFlushToolCalls(s, turn)
        }
      }
    }
  }

  /** Closes agy's ask_question call; the OpenCode question part shows the answer. */
  private settleNativeToolForUserInput(turn: ActiveTurn, toolCallId: string): void {
    const toolName = turn.activeNativeTools.get(toolCallId)
    if (toolName === undefined) return
    turn.activeNativeTools.delete(toolCallId)
    turn.relayedUpdateIds.add(toolCallId)
    this.emitPart(turn, {
      type: "tool-result",
      toolCallId,
      toolName,
      result: { status: "asked", message: "Asked the user with OpenCode's question tool." },
      isError: false,
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
  }

  private finishUnconfirmedNativeTools(turn: ActiveTurn): void {
    for (const [toolCallId, toolName] of turn.activeNativeTools) {
      this.emitPart(turn, {
        type: "tool-result",
        toolCallId,
        toolName,
        result: {
          status: "unknown",
          message: "ACP did not report a final status for this tool call.",
        },
        isError: true,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    turn.activeNativeTools.clear()
  }

  private finalizeTurnStop(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)

    const stopReason = turn.promptResult?.stopReason
    const unified: LanguageModelV3FinishReason["unified"] =
      stopReason === "max_tokens" ? "length" : "stop"

    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified, raw: stopReason ?? "end_turn" },
      usage: buildUsage(turn.promptResult?.usage, s.lastContextUsed),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })

    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    if (s.activeTurn === turn) {
      s.activeTurn = undefined
    }
    this.notifyChanged(s.sessionID)
  }

  private createImmediateTextStream(
    text: string,
    rawFinish: string,
  ): ReadableStream<LanguageModelV3StreamPart> {
    // Local harness statuses (cooldown blocks, restarts, missing CLI), not
    // turns that ran through `agy acp`. Tagged with a localStatus marker so
    // hasUnseenNonAcpAssistantHistory skips them: they are neither a completed
    // ACP handoff checkpoint nor a foreign model turn.
    const id = "t_1"
    const localMeta = { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } } as const
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: "stream-start", warnings: [] })
        controller.enqueue({
          type: "text-start",
          id,
          ...localMeta,
        })
        controller.enqueue({ type: "text-delta", id, delta: text })
        controller.enqueue({
          type: "text-end",
          id,
          ...localMeta,
        })
        controller.enqueue({
          type: "finish",
          finishReason: { unified: "stop", raw: rawFinish },
          usage: buildUsage(),
          ...localMeta,
        })
        controller.close()
      },
    })
  }

  createLanguageModel(requestedModelID: string): LanguageModelV3 {
    const bridge = this
    // `<model>@<account>` pins the turn to one account; the rest of the turn uses the plain model ID.
    const { modelID, accountId: pinnedAccountId } = splitAccountModelId(
      requestedModelID,
      this.accountsConfig.accounts,
    )
    return {
      specificationVersion: "v3",
      provider: ACP_PROVIDER_ID,
      modelId: requestedModelID,
      supportedUrls: {},
      async doGenerate(options: LanguageModelV3CallOptions) {
        const { stream } = await this.doStream(options)
        const reader = stream.getReader()
        const texts: string[] = []
        const reasonings: string[] = []
        let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: "stop" }
        let usage: LanguageModelV3Usage = buildUsage()

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          if (value.type === "text-delta") texts.push(value.delta)
          else if (value.type === "reasoning-delta") reasonings.push(value.delta)
          else if (value.type === "finish") {
            finishReason = value.finishReason
            usage = value.usage
          } else if (value.type === "error") {
            throw value.error
          }
        }
        const content: any[] = []
        if (reasonings.length > 0) content.push({ type: "reasoning", text: reasonings.join("") })
        if (texts.length > 0) content.push({ type: "text", text: texts.join("") })
        return {
          content,
          finishReason,
          usage,
          warnings: [],
        }
      },
      async doStream(options: LanguageModelV3CallOptions) {
        // One attempt on the session's current account. A quota stop that moved
        // the session to another account ends with ACCOUNT_ROTATED_FINISH and
        // withAccountRotationRetry runs the same request again there.
        const once = async (): Promise<{ stream: ReadableStream<LanguageModelV3StreamPart> }> => {
          options.abortSignal?.throwIfAborted()
          if (bridge.disposed) {
            return {
              stream: bridge.createImmediateTextStream(
                "Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.",
                "plugin_disposed",
              ),
            }
          }
          const hdrs = options.headers ?? {}
          const sessionID = String(hdrs["x-opencode-session-id"] ?? "__default__")
          const variant = String(hdrs["x-opencode-variant"] ?? "") || undefined
          const s = bridge.getOrCreateSession(sessionID)

          // Check if this is an OpenCode tool-result continuation step for an active ACP turn
          const existingTurn = s.activeTurn
          if (existingTurn && existingTurn.dispatchedCallIds.size > 0) {
            const matchedResults = extractToolResultsFromPrompt(
              options.prompt,
              existingTurn.dispatchedCallIds,
            )
            if (matchedResults.size > 0) {
              const stream = bridge.createBoundStream(s, existingTurn, options.abortSignal, (controller) => {
                while (existingTurn.bufferedParts.length > 0) {
                  controller.enqueue(existingTurn.bufferedParts.shift()!)
                }

                // Feed OpenCode's tool results back into the waiting HTTP MCP calls
                for (const callId of [...existingTurn.dispatchedCallIds]) {
                  existingTurn.dispatchedCallIds.delete(callId)
                  const pending = existingTurn.pendingMcpCalls.get(callId)
                  if (!pending) continue
                  existingTurn.pendingMcpCalls.delete(callId)
                  if (!pending.resolved) {
                    pending.resolved = true
                    try {
                      pending.abortCleanup?.()
                    } catch {}
                    pending.abortCleanup = undefined
                    const res = matchedResults.get(callId) ?? {
                      text: "Tool result missing for " + callId,
                      isError: true,
                    }
                    pending.resolve({
                      content: [{ type: "text", text: res.text }],
                      isError: res.isError,
                    })
                  } else {
                    try {
                      pending.abortCleanup?.()
                    } catch {}
                    pending.abortCleanup = undefined
                  }
                }

                if (existingTurn.promptSettled) {
                  if (existingTurn.promptError) {
                    bridge.finishControllerWithError(existingTurn, existingTurn.promptError)
                    s.activeTurn = undefined
                  } else {
                    bridge.finalizeTurnStop(s, existingTurn)
                  }
                } else if (!existingTurn.flushTimer && existingTurn.pendingMcpCalls.size > 0) {
                  bridge.scheduleFlushToolCalls(s, existingTurn)
                }
              })
              return { stream }
            }

            // Mismatched turn (user interrupted & sent new prompt): tear down stale activeTurn
            await bridge.handleInterrupt(sessionID, "Superseded by new prompt")
          } else if (existingTurn) {
            await bridge.handleInterrupt(sessionID, "Superseded by new prompt")
          }

          if (isSyntheticRestartAfterError(options.prompt)) {
            return {
              stream: bridge.createImmediateTextStream(
                "Skipped auto-resume after server restart because the previous Antigravity turn halted on an API error. Send a new message when ready.",
                "restart_skipped",
              ),
            }
          }

          await bridge.loadPersistedCooldown()

          // Per-pool breaker: the global cooldown blocks everything, otherwise
          // only the current turn's quota pool is gated — switching pools works
          // with zero lockout.
          const activeCooldown = bridge.cooldownForModel(modelID)
          if (activeCooldown) {
            const secs = Math.ceil((activeCooldown.until - Date.now()) / 1000)
            return {
              stream: bridge.createImmediateTextStream(
                `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${activeCooldown.reason}) to protect your account from retry loops.`,
                "circuit_open",
              ),
            }
          }

          // A real turn is starting on this session: it is no longer an idle
          // warmed session, so drop it from the LRU pool (eviction only bounds
          // sessions that never ran a turn).
          bridge.untrackWarmedIdle(sessionID)

          // Foreground reservation: protects `s.proc` from idle-LRU eviction
          // while ensureAcpSession / setModel await. Released once s.activeTurn
          // is installed (which then protects the session) or on early exit.
          s.foregroundCount = (s.foregroundCount ?? 0) + 1
          try {
            // A quota-cancelled prompt resolves asynchronously server-side; don't
          // fire a new prompt on the same live proc until the previous one has
          // settled. `s.settlingPrompt` stays installed as the shared recovery
          // barrier until the cancelled prompt settles OR the wedged proc is
          // replaced (including storage cleanup) — it is never cleared before
          // awaiting, so concurrent follow-ups all join the same barrier instead
          // of racing past it. Bounded wait — a wedged proc is torn down instead.
          // The wait is tied to the exact proc + startGeneration that owned the
          // prompt: only that owner is disposed, and only if still current.
          const settling = s.settlingPrompt
          const settlingProc = s.proc
          const settlingGeneration = s.startGeneration
          if (settling) {
            let settleTimer: ReturnType<typeof setTimeout> | undefined
            const hung = await Promise.race([
              settling.then(
                () => false,
                () => false,
              ),
              new Promise<true>((resolve) => {
                settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS)
              }),
            ])
            if (settleTimer) clearTimeout(settleTimer)
            if (hung) {
              if (
                settlingProc &&
                !settlingProc.isClosed &&
                s.proc === settlingProc &&
                s.startGeneration === settlingGeneration &&
                s.settlingPrompt === settling
              ) {
                bridge.intentionallyDisposed.add(settlingProc)
                bridge.activeProcs.delete(settlingProc)
                s.proc = undefined
                s.acpSessionId = undefined
                // Drop cached model/mode targets so the replacement proc below
                // is (re)configured instead of inheriting the wedged state.
                s.lastModelId = undefined
                s.lastModeApplied = undefined
                s.lastError =
                  "Previous Antigravity prompt did not settle in time; started a fresh session."
                // Await the removal so the replacement session below never
                // resumes the wedged id, even if storage is slow.
                await bridge.runStorageRemove(sessionID)
                try {
                  await settlingProc.dispose()
                } catch {}
                // Replaced (including storage cleanup): release the barrier.
                if (s.settlingPrompt === settling) s.settlingPrompt = undefined
              }
            }
            // Settled path: the tracked prompt clears `s.settlingPrompt` itself
            // on settle; the barrier stays until it does, so a concurrent
            // follow-up still joins it rather than racing past.
          }

          // The settling prompt may have tripped a pool breaker while we waited:
          // recheck AFTER the barrier (and before ensureAcpSession) so the
          // follow-up is blocked for that pool while unrelated pools proceed.
          {
            const postSettleCooldown = bridge.cooldownForModel(modelID)
            if (postSettleCooldown) {
              const secs = Math.ceil((postSettleCooldown.until - Date.now()) / 1000)
              return {
                stream: bridge.createImmediateTextStream(
                  `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${postSettleCooldown.reason}) to protect your account from retry loops.`,
                  "circuit_open",
                ),
              }
            }
          }

          // T3-Code-style create_with_handoff (v0.2.0): never hit a thread lock.
          // Normal ACP-to-ACP flow (no unseen non-ACP turns) uses the raw thin
          // prompt; switching back after normal-model turns starts a fresh agy
          // session on the SAME live proc (no respawn/re-auth) and sends a
          // plain-text-only handoff (no tool/reasoning replay).
          // Multi-account: keep the session's account unless it recently hit
          // this model's quota pool; then start on the next account with quota.
          await bridge.restoreSessionAccount(s)
          s.pinnedAccountId = pinnedAccountId
          bridge.assignAccountForTurn(s, quotaBucketForModel(modelID), pinnedAccountId)

          const needsHandoff = hasUnseenNonAcpAssistantHistory(options.prompt)
          if (needsHandoff) {
            await bridge.softResetForHandoff(sessionID)
          }

          // A failed resume ends the turn with a status message: a rejected stream would be retried by OpenCode Core.
          const resumeFailedResponse = (err: unknown) => {
            if (!(err instanceof AcpResumeFailedError)) return undefined
            const msg = `Could not resume the Antigravity session: ${err.message}. Send another message to try again, or run /agy-reset to start a fresh session.`
            s.lastError = msg
            bridge.notifyChanged(sessionID)
            return { stream: bridge.createImmediateTextStream(msg, "resume_failed") }
          }

          let ensured: { proc: AcpProcess; acpSessionId: string; freshSession: boolean }
          try {
            ensured = await bridge.ensureAcpSession(s)
          } catch (err) {
            if (err instanceof PluginDisposedError || bridge.disposed) {
              return {
                stream: bridge.createImmediateTextStream(
                  "Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.",
                  "plugin_disposed",
                ),
              }
            }
            if (err instanceof AgyNotFoundError || (err as NodeJS.ErrnoException)?.code === "ENOENT") {
              const msg = err instanceof Error ? err.message : String(err)
              s.lastError = msg
              bridge.notifyChanged(sessionID)
              return {
                stream: bridge.createImmediateTextStream(msg, "agy_unavailable"),
              }
            }
            const failed = resumeFailedResponse(err)
            if (failed) return failed
            throw err
          }
          let { proc, acpSessionId, freshSession } = ensured
          if (freshSession) s.pendingFreshHandoff = true
          let ensuredGeneration = s.startGeneration

          // Apply model + thinking level target
          const target = resolveAcpModelTarget(bridge.catalog, modelID, variant)
          const applyModelTarget = async (): Promise<void> => {
            if (s.lastModelId !== target.acpModelId) {
              try {
                await proc.setModel(acpSessionId, target.acpModelId)
              } catch {
                // Fallback to configOptions if combined ID isn't accepted on a model update
                await proc.setConfigOption(acpSessionId, "model", target.baseModelId).catch(() => {})
                if (target.thoughtLevel) {
                  await proc
                    .setConfigOption(acpSessionId, "thought_level", target.thoughtLevel)
                    .catch(() => {})
                }
              }
              s.lastModelId = target.acpModelId
            }
          }
          await applyModelTarget()

          // A resetSession landing during setModel disposes `proc` and clears the
          // session: revalidate BEFORE installing s.activeTurn or calling
          // proc.prompt. If the session moved on, retry setup with the current
          // session rather than prompting a disposed process. Empty session
          // slots (test-injected ensure stubs that return without installing)
          // are not stale — only a generation bump or a *different* installed
          // proc/id indicates a reset raced us.
          const isStaleInstall = (): boolean =>
            s.startGeneration !== ensuredGeneration ||
            (s.proc !== undefined && s.proc !== proc) ||
            (s.acpSessionId !== undefined && s.acpSessionId !== acpSessionId)
          if (isStaleInstall()) {
            let retry: Awaited<ReturnType<typeof bridge.ensureAcpSession>>
            try {
              retry = await bridge.ensureAcpSession(s)
            } catch (err) {
              const failed = resumeFailedResponse(err)
              if (failed) return failed
              throw err
            }
            proc = retry.proc
            acpSessionId = retry.acpSessionId
            freshSession = freshSession || retry.freshSession
            if (retry.freshSession) s.pendingFreshHandoff = true
            ensuredGeneration = s.startGeneration
            await applyModelTarget()
            if (isStaleInstall()) {
              throw new StaleAcpStartError()
            }
          }

          // T3-Code-style create_with_handoff: plain-text-only history when
          // switching back after normal-model turns, else raw thin prompt.
          // Zero outer system prompt, zero tool schemas, zero tool/reasoning replay.
          // Fallback: if session/resume failed on an existing ACP thread, the fresh
          // session/new owns no history — hand off prior turns as plain text so the
          // earlier conversation isn't silently lost. Brand-new conversations (a
          // single user turn, nothing prior) stay on the raw thin prompt.
          // pendingFreshHandoff covers the warm path: the fresh install happened
          // in an earlier call, so this turn consumes the flag to restore history.
          const nonSystemTurnCount = options.prompt.filter((m) => m.role !== "system").length
          const hadPendingFresh = s.pendingFreshHandoff === true
          // A cancelled setup can leave a fresh session installed without its
          // first prompt. On retry pendingFreshHandoff still triggers the handoff.
          const hadFreshStart = freshSession || hadPendingFresh
          if (hadPendingFresh && !freshSession) {
            // Warm-installed fresh session deferred its storage write: persist
            // on its first real turn.
            await bridge.runStorageSet(sessionID, acpSessionId)
          }
          options.abortSignal?.throwIfAborted()
          const promptBlocks =
            needsHandoff || (hadFreshStart && nonSystemTurnCount > 1)
              ? buildTextOnlyHandoffPromptBlocks(options.prompt, { maxChars: 16_000 })
              : buildThinAcpPromptBlocks(options.prompt)

          const turn: ActiveTurn = {
            bufferedParts: [],
            partSeq: 0,
             activeNativeTools: new Map(),
            relayedUpdateIds: new Set(),
            pendingMcpCalls: new Map(),
            dispatchedCallIds: new Set(),
            promptSettled: false,
          }
          s.lastContextUsed = undefined
          s.activeTurn = turn
          bridge.notifyChanged(sessionID)

          const stream = bridge.createBoundStream(s, turn, options.abortSignal, () => {
            if (options.abortSignal?.aborted) return
            s.pendingFreshHandoff = undefined
            // Consumed here but persisted only after the prompt settles
            // successfully: a failed first prompt retries with the preamble.
            let consumedPreambleSessionId: string | undefined
            if (s.pendingPreambleSessionId === acpSessionId) {
              consumedPreambleSessionId = acpSessionId
              s.pendingPreambleSessionId = undefined
              const preamble = bridge.readPreamble(s.sessionID, s.cwd)
              if (preamble !== undefined) promptBlocks.unshift({ type: "text", text: preamble })
            }
            const pending = proc.prompt(acpSessionId, promptBlocks)
            // Track the in-flight prompt so a follow-up turn waits for a
            // cancelled prompt to settle server-side before sending a new one
            // on the same live proc. Never rejects; clears itself on settle.
            const tracked: Promise<void> = pending.then(
              () => {
                if (s.settlingPrompt === tracked) s.settlingPrompt = undefined
              },
              () => {
                if (s.settlingPrompt === tracked) s.settlingPrompt = undefined
              },
            )
            s.settlingPrompt = tracked
            pending
              .then((res) => {
                if (turn.abortedOnApiError || bridge.disposed) return
                if (consumedPreambleSessionId !== undefined) {
                  // Fire-and-forget like before: settling has happened, and an
                  // await here would delay turn teardown by storage round-trips.
                  void bridge.runPreambleDeliveredSet(s.sessionID, consumedPreambleSessionId)
                }
                turn.promptSettled = true
                turn.promptResult = res
                s.lastError = null
                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer)
                  turn.flushTimer = undefined
                }
                for (const [id, call] of turn.pendingMcpCalls) {
                  if (call.emittedToOpenCode || call.userQuestion) continue
                  turn.pendingMcpCalls.delete(id)
                  try { call.abortCleanup?.() } catch {}
                  call.abortCleanup = undefined
                  if (!call.resolved) {
                    call.resolved = true
                    call.resolve({
                      content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
                      isError: true,
                    })
                  }
                }
                // Wait if any OpenCode tool call is still mid-roundtrip (shouldn't happen before HTTP reply, unless aborted)
                if (turn.dispatchedCallIds.size === 0 && turn.controller) {
                  bridge.finalizeTurnStop(s, turn)
                }
              })
              .catch((err) => {
                if (turn.abortedOnApiError || bridge.disposed) return
                if (consumedPreambleSessionId !== undefined && s.acpSessionId === consumedPreambleSessionId) {
                  // The first prompt never settled on a live session: re-arm so
                  // the retry still carries the preamble.
                  s.pendingPreambleSessionId = consumedPreambleSessionId
                }
                turn.promptSettled = true
                const error = err instanceof Error ? err : new Error(String(err))
                turn.promptError = error

                if (API_ERROR_ABORT_PATTERN.test(error.message)) {
                  turn.abortedOnApiError = true
                  if (isGlobalBreakerError(error.message)) {
                    // Fatal/auth-level: trip the global breaker and tear the session down.
                    const rec = bridge.tripCircuitBreaker(error.message, "global")
                    s.lastError = rec.reason
                    void bridge.runStorageRemove(sessionID)
                    bridge.intentionallyDisposed.add(proc)
                    bridge.activeProcs.delete(proc)
                    if (s.proc === proc) {
                      s.proc = undefined
                      s.acpSessionId = undefined
                    }
                    s.lastModelId = undefined
                    s.lastModeApplied = undefined
                    s.settlingPrompt = undefined
                    proc.killImmediate()
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted immediately after upstream API error to prevent retry loops:\n${error.message}`,
                      "api_error_halted",
                    )
                  } else {
                    // Model-pool quota: trip only this turn's bucket; keep the
                    // live proc, session id, and storage so a healthy pool
                    // resumes the same session seamlessly.
                    const bucket = quotaBucketForModel(s.lastModelId ?? modelID)
                    // Multi-account: move to the next account with quota left.
                    if (s.pinnedAccountId && ACCOUNT_QUOTA_PATTERN.test(error.message)) {
                      if (!proc.isClosed) proc.notifyCancel(acpSessionId)
                      bridge.finishPinnedQuota(s, turn, bucket, error.message)
                      bridge.notifyChanged(sessionID)
                      return
                    }
                    const fromAccount = s.accountId ?? bridge.accountsConfig.accounts[0]!.id
                    const nextAccount = bridge.rotateAccountOnQuota(s, bucket, error.message)
                    if (nextAccount) {
                      bridge.finishTurnAfterRotation(s, turn, bucket, fromAccount, nextAccount, error.message)
                      bridge.notifyChanged(sessionID)
                      return
                    }
                    const rec = bridge.tripCircuitBreaker(error.message, bucket)
                    s.lastError = rec.reason
                    if (!proc.isClosed) {
                      proc.notifyCancel(acpSessionId)
                    }
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted this turn on a quota error (60s cooldown for this model pool — other pools are unaffected, switch models to continue immediately):\n${error.message}`,
                      "quota_cooldown",
                    )
                  }
                  bridge.notifyChanged(sessionID)
                  return
                }

                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer)
                  turn.flushTimer = undefined
                }
                for (const c of turn.pendingMcpCalls.values()) {
                  if (!c.resolved) {
                    c.resolved = true
                    try {
                      c.abortCleanup?.()
                    } catch {}
                    c.abortCleanup = undefined
                    c.resolve({ content: [{ type: "text", text: error.message }], isError: true })
                  } else {
                    try {
                      c.abortCleanup?.()
                    } catch {}
                    c.abortCleanup = undefined
                  }
                }
                turn.pendingMcpCalls.clear()
                turn.dispatchedCallIds.clear()

                s.lastError = error.message
                bridge.finishControllerWithError(turn, error)
                if (s.activeTurn === turn) s.activeTurn = undefined
                bridge.notifyChanged(sessionID)
              })
          })

          return { stream }
          } finally {
            s.foregroundCount = Math.max(0, (s.foregroundCount ?? 1) - 1)
          }
        }
        const first = await once()
        return { stream: bridge.withAccountRotationRetry(first.stream, once) }
      },
    }
  }
}
