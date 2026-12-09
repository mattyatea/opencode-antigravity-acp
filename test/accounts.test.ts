import { beforeEach, describe, expect, test } from "bun:test"
import path from "node:path"
import { Effect } from "effect"
import {
  DEFAULT_ACCOUNTS_CONFIG,
  accountArgs,
  accountEnv,
  parseAccountsConfig,
  splitAccountModelId,
  type AcpAccountsConfig,
} from "../src/accounts.js"
import { ACCOUNT_ROTATED_FINISH, SessionBridgeManager } from "../src/session-bridge.js"

const QUOTA_ERROR = "API error (attempt 1): RESOURCE_EXHAUSTED (code 429): Individual quota reached"

beforeEach(() => {
  process.env.ANTIGRAVITY_ACP_PREAMBLE = "off"
})

function makeMockCtx(initialStorage?: Record<string, unknown>) {
  const store = new Map<string, unknown>(Object.entries(initialStorage ?? {}))
  return {
    store,
    ctx: {
      location: { directory: "/tmp/acp-test-dir" },
      storage: {
        get: (k: string) => Effect.succeed(store.get(k)),
        set: (k: string, v: unknown) => Effect.sync(() => void store.set(k, v)),
        remove: (k: string) => Effect.sync(() => void store.delete(k)),
      },
      session: {
        get: () => Effect.succeed({ location: { directory: "/tmp/acp-test-dir" } }),
        update: () => Effect.void,
      },
      permission: { assert: () => Effect.void },
    } as any,
  }
}

async function readAllParts(stream: ReadableStream<any>) {
  const reader = stream.getReader()
  const parts: any[] = []
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
  }
  return parts
}

const textOf = (parts: any[]) =>
  parts
    .filter((p) => p.type === "text-delta")
    .map((p) => p.delta)
    .join("")

type PromptBehavior = (ctx: { sessionId: string; onUpdate?: (sid: string, u: any) => void }) => Promise<any>

/**
 * Fake `agy acp` factory. `behaviors[accountKey]` is a queue of prompt
 * behaviors per account (keyed by `--gemini-dir` or "default").
 */
function makeFactory(behaviors: Record<string, PromptBehavior[]>) {
  const procs: { account: string; opts: any; fake: any }[] = []
  const create = (opts: any) => {
    const args: string[] = opts.extraArgs ?? []
    const i = args.indexOf("--gemini-dir")
    const account = i >= 0 ? args[i + 1]! : "default"
    const state = { closed: false, killed: false, prompts: 0 }
    const fake: any = {
      get isClosed() {
        return state.closed
      },
      initialize: async () => ({}),
      authenticate: async () => ({}),
      newSession: async () => ({ sessionId: `acp-${account}-${procs.length}` }),
      resumeSession: async (p: any) => ({ sessionId: p.sessionId }),
      setModel: async () => {},
      setMode: async () => {},
      setConfigOption: async () => {},
      closeSession: async () => {},
      notifyCancel: () => {},
      cancel: async () => {},
      killImmediate: () => {
        state.killed = true
        state.closed = true
      },
      dispose: async () => {
        state.closed = true
      },
      prompt: async (sessionId: string) => {
        state.prompts++
        const next = behaviors[account]?.shift()
        if (!next) return { stopReason: "end_turn" }
        return next({ sessionId, onUpdate: opts.onUpdate })
      },
      _state: state,
    }
    procs.push({ account, opts, fake })
    return fake
  }
  return { create, procs }
}

const say =
  (text: string): PromptBehavior =>
  async ({ sessionId, onUpdate }) => {
    onUpdate?.(sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text } })
    return { stopReason: "end_turn" }
  }

const failWithQuota: PromptBehavior = async () => {
  throw new Error(QUOTA_ERROR)
}

const quotaChunk: PromptBehavior = async ({ sessionId, onUpdate }) => {
  onUpdate?.(sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: QUOTA_ERROR } })
  return { stopReason: "end_turn" }
}

const twoAccounts: AcpAccountsConfig = {
  accounts: [{ id: "main" }, { id: "sub", geminiDir: "/tmp/agy-sub" }],
  exhaustedMs: 60 * 60 * 1000,
}

function turn(lmModel: string, sessionID: string, text = "hello") {
  return {
    prompt: [{ role: "user", content: [{ type: "text", text }] }],
    headers: { "x-opencode-session-id": sessionID },
  } as any
}

describe("accounts config", () => {
  test("parses accounts, expands ~, drops invalid and duplicate entries", () => {
    const env = { HOME: "/home/u" } as NodeJS.ProcessEnv
    const cfg = parseAccountsConfig(
      {
        accounts: [
          { id: "main" },
          { id: "sub", geminiDir: "~/.agy-accounts/sub" },
          { id: "sub", geminiDir: "/dup" },
          { geminiDir: "/no-id" },
          "junk",
        ],
        exhaustedMinutes: 30,
      },
      env,
    )
    expect(cfg.accounts).toEqual([{ id: "main" }, { id: "sub", geminiDir: path.resolve("/home/u/.agy-accounts/sub") }])
    expect(cfg.exhaustedMs).toBe(30 * 60_000)
  })

  test("falls back to the single default login", () => {
    expect(parseAccountsConfig(undefined)).toEqual(DEFAULT_ACCOUNTS_CONFIG)
    expect(parseAccountsConfig({ accounts: [] }).accounts).toEqual(DEFAULT_ACCOUNTS_CONFIG.accounts)
  })

  test("only directory accounts get --gemini-dir and file token storage", () => {
    expect(accountArgs({ id: "main" })).toEqual([])
    expect(accountEnv({ id: "main" })).toEqual({})
    expect(accountArgs({ id: "sub", geminiDir: "/x" })).toEqual(["--gemini-dir", "/x"])
    expect(accountEnv({ id: "sub", geminiDir: "/x" })).toEqual({ AGY_CLI_FORCE_FILE_TOKEN_STORAGE: "1" })
  })
})

describe("account-pinned models (<model>@<account>)", () => {
  test("splits only suffixes that name a configured account", () => {
    const accounts = twoAccounts.accounts
    expect(splitAccountModelId("gemini-4-neon@sub", accounts)).toEqual({ modelID: "gemini-4-neon", accountId: "sub" })
    expect(splitAccountModelId("gemini-4-neon@nope", accounts)).toEqual({ modelID: "gemini-4-neon@nope" })
    expect(splitAccountModelId("gemini-4-neon", accounts)).toEqual({ modelID: "gemini-4-neon" })
  })

  test("a pinned model runs on its account from the first turn", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ "/tmp/agy-sub": [say("from sub")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen@sub")
    expect(lm.modelId).toBe("gemini-4-hydrogen@sub")
    const parts = await readAllParts((await lm.doStream(turn("x", "ses-pin-1"))).stream)
    expect(textOf(parts)).toContain("from sub")
    expect(f.procs.map((p) => p.account)).toEqual(["/tmp/agy-sub"])
    await bridge.disposeAll()
  })

  test("quota on a pinned account stops without rotating or a pool-wide cooldown", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota], "/tmp/agy-sub": [say("sub works")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const pinnedMain = bridge.createLanguageModel("gemini-4-hydrogen@main")
    const parts = await readAllParts((await pinnedMain.doStream(turn("x", "ses-pin-2"))).stream)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_account_pinned")
    expect(textOf(parts)).toContain('"(sub)"')
    expect(f.procs.map((p) => p.account)).toEqual(["default"])
    expect(bridge.getState("ses-pin-2").cooldownUntil).toBeNull()

    // Switching the same chat to the sub account's model works right away.
    const pinnedSub = bridge.createLanguageModel("gemini-4-hydrogen@sub")
    const parts2 = await readAllParts((await pinnedSub.doStream(turn("x", "ses-pin-2", "again"))).stream)
    expect(textOf(parts2)).toContain("sub works")
    expect(f.procs.map((p) => p.account)).toEqual(["default", "/tmp/agy-sub"])
    expect(f.procs[0]!.fake._state.killed).toBe(true)
    await bridge.disposeAll()
  })

  test("automatic sessions skip an account a pinned model exhausted", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota], "/tmp/agy-sub": [say("auto on sub")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    await readAllParts((await bridge.createLanguageModel("gemini-4-hydrogen@main").doStream(turn("x", "ses-pin-3"))).stream)
    const auto = await readAllParts((await bridge.createLanguageModel("gemini-4-hydrogen").doStream(turn("x", "ses-pin-4"))).stream)
    expect(textOf(auto)).toContain("auto on sub")
    expect(f.procs.map((p) => p.account)).toEqual(["default", "/tmp/agy-sub"])
    await bridge.disposeAll()
  })
})

describe("bypassPermissions", () => {
  async function runOnce(accounts: AcpAccountsConfig) {
    const { ctx } = makeMockCtx()
    const modes: string[] = []
    const f = makeFactory({})
    const create = (opts: any) => {
      const fake = f.create(opts)
      fake.setMode = async (_sid: string, mode: string) => {
        modes.push(mode)
      }
      return fake
    }
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, { createProc: create, accounts })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-bypass"))).stream)
    await bridge.disposeAll()
    return { opts: f.procs[0]!.opts, modes }
  }

  test("parses the flag", () => {
    expect(parseAccountsConfig({ bypassPermissions: true }).bypassPermissions).toBe(true)
    expect(parseAccountsConfig({ bypassPermissions: "yes" }).bypassPermissions).toBeUndefined()
  })

  test("spawns with --dangerously-skip-permissions and runs Auto as agy's unsandboxed default mode", async () => {
    const { opts, modes } = await runOnce({ ...DEFAULT_ACCOUNTS_CONFIG, bypassPermissions: true })
    expect(opts.dangerouslySkipPermissions).toBe(true)
    expect(modes).toEqual(["default"])
  })

  test("off by default: no skip flag, Auto stays agy's auto mode", async () => {
    const { opts, modes } = await runOnce(DEFAULT_ACCOUNTS_CONFIG)
    expect(opts.dangerouslySkipPermissions).toBe(false)
    expect(modes).toEqual(["auto"])
  })
})

describe("account rotation on quota", () => {
  test("a quota-failed prompt is retried on the next account in the same stream", async () => {
    const { ctx, store } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota], "/tmp/agy-sub": [say("hello from sub")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-1"))).stream)

    expect(parts.filter((p) => p.type === "stream-start").length).toBe(1)
    expect(parts.filter((p) => p.type === "finish").length).toBe(1)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).not.toBe(ACCOUNT_ROTATED_FINISH)
    const text = textOf(parts)
    expect(text).toContain('account "main" hit its gemini quota')
    expect(text).toContain("hello from sub")

    expect(f.procs.map((p) => p.account)).toEqual(["default", "/tmp/agy-sub"])
    expect(f.procs[0]!.fake._state.killed).toBe(true)
    expect(f.procs[1]!.opts.extraEnv).toEqual({ AGY_CLI_FORCE_FILE_TOKEN_STORAGE: "1" })
    // No pool breaker while another account still had quota.
    expect(bridge.getState("ses-rot-1").cooldownUntil).toBeNull()
    expect(store.get("antigravity-acp:account:ses-rot-1")).toBe("sub")

    // The session stays on "sub" for the next turn: no new spawn.
    const parts2 = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-1", "again"))).stream)
    expect(parts2.some((p) => p.type === "error")).toBe(false)
    expect(f.procs.length).toBe(2)
    await bridge.disposeAll()
  })

  test("a quota chunk from agy is retried on the next account too", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [quotaChunk], "/tmp/agy-sub": [say("sub answer")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("claude-opus-5-5")
    const parts = await readAllParts((await lm.doStream(turn("claude-opus-5-5", "ses-rot-2"))).stream)
    const text = textOf(parts)
    expect(text).toContain("claude-gpt quota")
    expect(text).toContain("sub answer")
    expect(text).not.toContain("RESOURCE_EXHAUSTED")
    expect(f.procs.length).toBe(2)
    await bridge.disposeAll()
  })

  test("new sessions start on the account that last worked for that pool", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota], "/tmp/agy-sub": [say("a"), say("b")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-a"))).stream)
    await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-b"))).stream)
    expect(f.procs.map((p) => p.account)).toEqual(["default", "/tmp/agy-sub", "/tmp/agy-sub"])
    await bridge.disposeAll()
  })

  test("with every account exhausted the normal pool breaker takes over", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota], "/tmp/agy-sub": [failWithQuota] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-3"))).stream)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_cooldown")
    expect(f.procs.length).toBe(2)
    expect(bridge.getState("ses-rot-3").cooldownUntil).toBeGreaterThan(Date.now())

    // Blocked by the breaker: no further spawn or prompt.
    const blocked = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-3", "x"))).stream)
    expect(blocked.find((p) => p.type === "finish")?.finishReason?.raw).toBe("circuit_open")
    expect(f.procs.length).toBe(2)
    await bridge.disposeAll()
  })

  test("output before the quota error is not duplicated: the user is asked to resend", async () => {
    const { ctx } = makeMockCtx()
    const partialThenQuota: PromptBehavior = async ({ sessionId, onUpdate }) => {
      onUpdate?.(sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "partial " } })
      onUpdate?.(sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: QUOTA_ERROR } })
      return { stopReason: "end_turn" }
    }
    const f = makeFactory({ default: [partialThenQuota], "/tmp/agy-sub": [say("next")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-4"))).stream)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_account_switched")
    expect(textOf(parts)).toContain("Send your message again")
    expect(f.procs.length).toBe(1)

    // The next message runs on "sub".
    const parts2 = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-4", "go"))).stream)
    expect(textOf(parts2)).toContain("next")
    expect(f.procs.map((p) => p.account)).toEqual(["default", "/tmp/agy-sub"])
    await bridge.disposeAll()
  })

  test("after a reload the session returns to the account that owns its stored id", async () => {
    const { ctx } = makeMockCtx({
      "antigravity-acp:session:ses-rot-5": "acp-old",
      "antigravity-acp:account:ses-rot-5": "sub",
    })
    const resumed: string[] = []
    const f = makeFactory({})
    const create = (opts: any) => {
      const fake = f.create(opts)
      fake.resumeSession = async (p: any) => {
        resumed.push(p.sessionId)
        return { sessionId: p.sessionId }
      }
      return fake
    }
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-5"))).stream)
    // Restored onto "sub", the owner of the stored id, and resumed there.
    expect(f.procs.map((p) => p.account)).toEqual(["/tmp/agy-sub"])
    expect(resumed).toEqual(["acp-old"])
    await bridge.disposeAll()
  })

  test("the rotation notice is not localStatus, so the retried answer stays in handoff history", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota], "/tmp/agy-sub": [say("kept")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-6"))).stream)
    const marked = parts.filter((p) => p.providerMetadata?.["antigravity-acp"]?.localStatus === true)
    expect(marked).toEqual([])
    await bridge.disposeAll()
  })

  test("a transient non-quota API error keeps the account and uses the upstream breaker", async () => {
    const { ctx } = makeMockCtx()
    const transient: PromptBehavior = async () => {
      throw new Error("API error (attempt 1): UNAVAILABLE (code 503): backend overloaded")
    }
    const f = makeFactory({ default: [transient], "/tmp/agy-sub": [say("unused")] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: twoAccounts,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-7"))).stream)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_cooldown")
    expect(f.procs.map((p) => p.account)).toEqual(["default"])
    expect(f.procs[0]!.fake._state.killed).toBe(false)
    await bridge.disposeAll()
  })

  test("three accounts: two rotations in one stream, then the third account answers", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({
      default: [quotaChunk],
      "/tmp/agy-sub": [quotaChunk],
      "/tmp/agy-third": [say("third answer")],
    })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: {
        accounts: [...twoAccounts.accounts, { id: "third", geminiDir: "/tmp/agy-third" }],
        exhaustedMs: twoAccounts.exhaustedMs,
      },
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-8"))).stream)
    expect(f.procs.map((p) => p.account)).toEqual(["default", "/tmp/agy-sub", "/tmp/agy-third"])
    expect(parts.filter((p) => p.type === "stream-start").length).toBe(1)
    const finishes = parts.filter((p) => p.type === "finish")
    expect(finishes.length).toBe(1)
    expect(finishes[0].finishReason.raw).not.toBe(ACCOUNT_ROTATED_FINISH)
    expect(textOf(parts)).toContain("third answer")
    await bridge.disposeAll()
  })

  test("three accounts all exhausted end at the breaker without leaking account_rotated", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({
      default: [quotaChunk],
      "/tmp/agy-sub": [quotaChunk],
      "/tmp/agy-third": [quotaChunk],
    })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: {
        accounts: [...twoAccounts.accounts, { id: "third", geminiDir: "/tmp/agy-third" }],
        exhaustedMs: twoAccounts.exhaustedMs,
      },
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-rot-9"))).stream)
    expect(f.procs.length).toBe(3)
    const finishes = parts.filter((p) => p.type === "finish")
    expect(finishes.length).toBe(1)
    expect(finishes[0].finishReason.raw).toBe("quota_cooldown")
    await bridge.disposeAll()
  })

  test("a single account keeps the upstream breaker behavior", async () => {
    const { ctx } = makeMockCtx()
    const f = makeFactory({ default: [failWithQuota] })
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-test-dir", undefined, {
      createProc: f.create,
      accounts: DEFAULT_ACCOUNTS_CONFIG,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const parts = await readAllParts((await lm.doStream(turn("gemini-4-hydrogen", "ses-one"))).stream)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.raw).toBe("quota_cooldown")
    expect(f.procs.length).toBe(1)
    expect(f.procs[0]!.opts.extraArgs).toEqual([])
    await bridge.disposeAll()
  })
})
