import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import { DEFAULT_ACCOUNTS_CONFIG } from "../src/accounts.js"
import { McpRelayServer } from "../src/mcp-relay.js"
import { SessionBridgeManager, ocGatewayCall } from "../src/session-bridge.js"

beforeEach(() => {
  process.env.ANTIGRAVITY_ACP_PREAMBLE = "off"
})

afterEach(() => {
  delete process.env.ANTIGRAVITY_ACP_TOOL_GATEWAY
})

function makeMockCtx(serve?: (input: any) => Effect.Effect<unknown>) {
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
    ...(serve ? { mcp: { serve } } : {}),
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

const post = (server: McpRelayServer, sessionID: string, body: unknown) =>
  fetch(server.urlForSession(sessionID), {
    method: "POST",
    headers: { "content-type": "application/json", Authorization: `Bearer ${server.token}` },
    body: JSON.stringify(body),
  })

describe("direct MCP gateway (ctx.mcp.serve)", () => {
  test("the loopback server hands every message to serve and answers 202 for notifications", async () => {
    const seen: Array<{ sessionID: string; message: any }> = []
    const server = new McpRelayServer({
      getTools: () => {
        throw new Error("the relay list must not be used")
      },
      callTool: () => {
        throw new Error("the relay call must not be used")
      },
      serve: async (sessionID, message: any) => {
        seen.push({ sessionID, message })
        return message.id === undefined ? undefined : { jsonrpc: "2.0", id: message.id, result: { ok: true } }
      },
    })
    await server.start()
    try {
      const answered = await post(server, "ses_1", { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "x" } })
      expect(answered.status).toBe(200)
      expect(await answered.json()).toEqual({ jsonrpc: "2.0", id: 7, result: { ok: true } })
      const notified = await post(server, "ses_1", { jsonrpc: "2.0", method: "notifications/initialized" })
      expect(notified.status).toBe(202)
      expect(seen.map((item) => item.sessionID)).toEqual(["ses_1", "ses_1"])
      const unauthorized = await fetch(server.urlForSession("ses_1"), { method: "POST", body: "{}" })
      expect(unauthorized.status).toBe(401)
    } finally {
      await server.stop()
    }
  })

  test("is used only when OpenCode has ctx.mcp.serve, and can be turned off", () => {
    const serve = () => Effect.succeed(undefined)
    const opts = { accounts: DEFAULT_ACCOUNTS_CONFIG }
    expect(new SessionBridgeManager(makeMockCtx(serve), "/tmp/acp-test-dir", undefined, opts).directGateway).toBe(true)
    expect(new SessionBridgeManager(makeMockCtx(), "/tmp/acp-test-dir", undefined, opts).directGateway).toBe(false)
    process.env.ANTIGRAVITY_ACP_TOOL_GATEWAY = "relay"
    expect(new SessionBridgeManager(makeMockCtx(serve), "/tmp/acp-test-dir", undefined, opts).directGateway).toBe(false)
  })

  test("asks OpenCode with the session, the message, and agy's own tools left out", async () => {
    const inputs: any[] = []
    const bridge = new SessionBridgeManager(
      makeMockCtx((input) =>
        Effect.sync(() => {
          inputs.push(input)
          return { jsonrpc: "2.0", id: input.message.id, result: { tools: [] } }
        }),
      ),
      "/tmp/acp-test-dir",
      undefined,
      { accounts: DEFAULT_ACCOUNTS_CONFIG },
    )
    await bridge.mcpRelay.start()
    try {
      const response = await post(bridge.mcpRelay, "ses_gw", { jsonrpc: "2.0", id: 1, method: "tools/list" })
      expect(await response.json()).toEqual({ jsonrpc: "2.0", id: 1, result: { tools: [] } })
      expect(inputs[0].sessionID).toBe("ses_gw")
      expect(inputs[0].message).toEqual({ jsonrpc: "2.0", id: 1, method: "tools/list" })
      expect(inputs[0].exclude).toEqual(expect.arrayContaining(["read", "write", "edit", "bash", "grep", "glob", "question"]))
    } finally {
      await bridge.disposeAll()
    }
  })

  test("reads the OpenCode tool and arguments of agy's oc calls", () => {
    expect(ocGatewayCall("mcp_oc_execute", { code: "return 1" })).toEqual({ tool: "execute", input: { code: "return 1" } })
    expect(
      ocGatewayCall("call_mcp_tool", { ServerName: "oc", ToolName: "subagent", Arguments: '{"agent":"explore"}' }),
    ).toEqual({ tool: "subagent", input: { agent: "explore" } })
    expect(ocGatewayCall("call_mcp_tool", { ServerName: "github", ToolName: "x" })).toBeUndefined()
    expect(ocGatewayCall("run_command", { CommandLine: "ls" })).toBeUndefined()
  })

  test("shows agy's oc call as a finished provider-executed tool and keeps the step going", async () => {
    const ocArgs = { ServerName: "oc", ToolName: "execute", Arguments: { code: "return 1+1" } }
    const bridge = new SessionBridgeManager(makeMockCtx(() => Effect.succeed(undefined)), "/tmp/acp-test-dir", undefined, {
      accounts: DEFAULT_ACCOUNTS_CONFIG,
      createProc: ({ onUpdate }: any) =>
        ({
          isClosed: false,
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: "acp-gw" }),
          setModel: async () => {},
          setMode: async () => {},
          notifyCancel: () => {},
          killImmediate: () => {},
          dispose: async () => {},
          prompt: async (sessionId: string) => {
            onUpdate?.(sessionId, {
              sessionUpdate: "tool_call",
              toolCallId: "wrap-gw",
              name: "call_mcp_tool",
              status: "in_progress",
              rawInput: ocArgs,
            })
            onUpdate?.(sessionId, {
              sessionUpdate: "tool_call_update",
              toolCallId: "wrap-gw",
              name: "call_mcp_tool",
              status: "completed",
              rawOutput: "2",
            })
            onUpdate?.(sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done" } })
            return { stopReason: "end_turn" }
          },
        }) as any,
    })
    const lm = bridge.createLanguageModel("gemini-4-hydrogen")
    const { stream } = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "run it" }] }],
      headers: { "x-opencode-session-id": "ses-gw" },
    } as any)
    const parts = await readAllParts(stream)
    const call = parts.find((p) => p.type === "tool-call" && p.toolCallId === "wrap-gw")
    expect(call).toMatchObject({ toolName: "oc_execute", providerExecuted: true })
    expect(JSON.parse(call.input)).toEqual({ code: "return 1+1" })
    expect(parts.find((p) => p.type === "tool-result" && p.toolCallId === "wrap-gw")).toMatchObject({
      toolName: "oc_execute",
      isError: false,
    })
    // No OpenCode-side tool call, so the step is not ended for OpenCode to run anything.
    expect(parts.some((p) => p.type === "tool-call" && p.providerExecuted === false)).toBe(false)
    expect(parts.find((p) => p.type === "finish")?.finishReason?.unified).toBe("stop")
    await bridge.disposeAll()
  })
})
