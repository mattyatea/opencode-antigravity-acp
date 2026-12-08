import { beforeEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import { DEFAULT_ACCOUNTS_CONFIG } from "../src/accounts.js"
import { SessionBridgeManager, isOcRelayToolCall } from "../src/session-bridge.js"

beforeEach(() => {
  process.env.ANTIGRAVITY_ACP_PREAMBLE = "off"
})

function makeMockCtx() {
  const store = new Map<string, unknown>()
  return {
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
  } as any
}

async function readAllParts(stream: ReadableStream<any>, ms = 3000) {
  const reader = stream.getReader()
  const parts: any[] = []
  const deadline = Date.now() + ms
  for (;;) {
    const next = await Promise.race([
      reader.read(),
      new Promise<"timeout">((r) => setTimeout(() => r("timeout"), Math.max(1, deadline - Date.now()))),
    ])
    if (next === "timeout") throw new Error(`stream did not finish; parts so far: ${parts.map((p) => p.type).join(",")}`)
    if (next.done) break
    parts.push(next.value)
  }
  return parts
}

const ocArgs = { ServerName: "oc", ToolName: "execute", Arguments: { code: "return 1+1" } }

/** A fake agy whose prompt opens agy's own call_mcp_tool and then relays the call to OpenCode. */
function bridgeWithLazyMcpCall(updates: (sid: string) => any[]) {
  let bridge!: SessionBridgeManager
  bridge = new SessionBridgeManager(makeMockCtx(), "/tmp/acp-test-dir", undefined, {
    accounts: DEFAULT_ACCOUNTS_CONFIG,
    createProc: ({ onUpdate }: any) =>
      ({
        isClosed: false,
        initialize: async () => ({}),
        authenticate: async () => ({}),
        newSession: async () => ({ sessionId: "acp-relay" }),
        setModel: async () => {},
        setMode: async () => {},
        notifyCancel: () => {},
        killImmediate: () => {},
        dispose: async () => {},
        prompt: (sessionId: string) => {
          const [first, ...rest] = updates(sessionId)
          onUpdate?.(sessionId, first)
          // agy now calls the relay and waits for OpenCode's answer.
          void (bridge as any).handleIncomingMcpCall("ses-relay", "execute", ocArgs.Arguments, new AbortController().signal)
          for (const u of rest) onUpdate?.(sessionId, u)
          return new Promise(() => {}) // the prompt stays open until the relayed result returns
        },
      }) as any,
  })
  return bridge
}

describe("lazy MCP relay (agy call_mcp_tool)", () => {
  test("recognises call_mcp_tool for the oc server as a relay wrapper", () => {
    expect(isOcRelayToolCall("call_mcp_tool", ocArgs)).toBe(true)
    expect(isOcRelayToolCall("call_mcp_tool", { ServerName: "github" })).toBe(false)
    expect(isOcRelayToolCall("mcp_oc_execute", undefined)).toBe(true)
    expect(isOcRelayToolCall("run_command", ocArgs)).toBe(false)
  })

  test("a call_mcp_tool wrapper does not deadlock the relayed OpenCode tool call", async () => {
    const bridge = bridgeWithLazyMcpCall(() => [
      { sessionUpdate: "tool_call", toolCallId: "wrap-1", name: "call_mcp_tool", status: "in_progress", rawInput: ocArgs },
    ])
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const { stream } = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "run it" }] }],
      headers: { "x-opencode-session-id": "ses-relay" },
    } as any)
    const parts = await readAllParts(stream)
    const call = parts.find((p) => p.type === "tool-call" && p.providerExecuted === false)
    expect(call?.toolName).toBe("execute")
    expect(parts.find((p) => p.type === "finish")?.finishReason?.unified).toBe("tool-calls")
    // The wrapper itself is not shown as a second, never-ending native tool.
    expect(parts.some((p) => p.type === "tool-call" && p.toolCallId === "wrap-1")).toBe(false)
    await bridge.disposeAll()
  })

  test("a wrapper identified only by a later update stops blocking the relay", async () => {
    const bridge = bridgeWithLazyMcpCall((sid) => [
      { sessionUpdate: "tool_call", toolCallId: "wrap-2", name: "call_mcp_tool", status: "pending" },
      { sessionUpdate: "tool_call_update", toolCallId: "wrap-2", name: "call_mcp_tool", status: "in_progress", rawInput: ocArgs },
    ])
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const { stream } = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "run it" }] }],
      headers: { "x-opencode-session-id": "ses-relay" },
    } as any)
    const parts = await readAllParts(stream)
    expect(parts.find((p) => p.type === "tool-call" && p.providerExecuted === false)?.toolName).toBe("execute")
    expect(parts.find((p) => p.type === "finish")?.finishReason?.unified).toBe("tool-calls")
    await bridge.disposeAll()
  })
})
