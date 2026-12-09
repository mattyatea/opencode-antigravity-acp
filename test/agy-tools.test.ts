import { describe, expect, test } from "bun:test"
import { adaptOcResponseForAgy, isHiddenFromAgy, summarizeCodeModeCatalog } from "../src/agy-tools.js"

const instructions = `# Code Mode

Scope discovery with a known tool-owner \`namespace\`.

- search(query: string | {
  namespace?: string,
}): {}

## Code Mode tools (call only inside \`execute\`)

- 7si (5 tools, none shown)
- automation (5 tools, none shown) // Schedule recurring or one-off jobs (cron jobs, timers). Each one runs a prompt.
- colab (10 tools, none shown)
- glob (1 tool)
  - tools.glob({
  pattern: string,
}): Promise<{}>
- opencode (27 tools, 10 shown) // Tools for managing OpenCode itself, such as sessions and worktrees.
  - tools.opencode.task_create({
  title: string,
}): Promise<{}>
  - tools.opencode.task_tree(): Promise<{}>
`

describe("agy tool shaping", () => {
  test("summarizes namespaces and shown signatures from the Code Mode catalog", () => {
    const s = summarizeCodeModeCatalog(instructions)!
    expect(s).toContain("7si (5)")
    expect(s).toContain("automation (5) — Schedule recurring or one-off jobs (cron jobs, timers)")
    expect(s).toContain("glob;")
    expect(s).toContain("opencode (27) — Tools for managing OpenCode itself, such as sessions and worktrees")
    expect(s).toContain("tools.glob, tools.opencode.task_create, tools.opencode.task_tree")
    expect(s).toContain("search(")
  })

  test("no catalog section, no summary", () => {
    expect(summarizeCodeModeCatalog("plain server instructions")).toBeUndefined()
  })

  test("hides voice tools and loads execute eagerly with the catalog summary", () => {
    const response = {
      jsonrpc: "2.0",
      id: 2,
      result: {
        tools: [
          { name: "execute", description: "Run JavaScript.", inputSchema: {} },
          { name: "subagent", description: "Spawn.", inputSchema: {} },
          { name: "voice_list_tasks", description: "Voice.", inputSchema: {} },
        ],
      },
    }
    const out = adaptOcResponseForAgy(response, "tools/list", "CATALOG") as any
    expect(out.result.tools.map((t: any) => t.name)).toEqual(["execute", "subagent"])
    expect(out.result.tools[0].description).toBe("Run JavaScript.\n\nCATALOG")
    expect(out.result.tools[0]._meta).toEqual({ "antigravity/alwaysLoad": true })
    expect(out.result.tools[1]._meta).toBeUndefined()
    expect(out.id).toBe(2)
  })

  test("other methods pass through unchanged", () => {
    const r = { jsonrpc: "2.0", id: 1, result: { content: [] } }
    expect(adaptOcResponseForAgy(r, "tools/call", "CATALOG")).toBe(r)
  })

  test("voice tools are hidden, others are not", () => {
    expect(isHiddenFromAgy("voice_send_message")).toBe(true)
    expect(isHiddenFromAgy("execute")).toBe(false)
  })
})
