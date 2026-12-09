/**
 * Shapes the `oc` MCP server for agy.
 *
 * agy (1.5.26+) loads client MCP tools lazily: the model sees only tool names
 * and reads each definition from disk before calling it, and the server's
 * `instructions` (OpenCode's Code Mode catalog) are saved to a file the model
 * rarely opens. So agy could not tell that, say, OpenCode's task tree lives
 * at `tools.opencode.task_tree` inside `execute`, and guessed at other tools.
 *
 * This keeps the tool list honest without touching the system prompt:
 * - `execute` is marked `_meta["antigravity/alwaysLoad"]` (agy's per-tool
 *   opt-in to eager loading), and its description carries a short summary of
 *   the Code Mode catalog (namespaces, shown signatures, how to search).
 * - Tools that do not work from agy (OpenCode's desktop voice controls) are
 *   left out of the list.
 */

/** OpenCode tools that only make sense for the desktop voice assistant; they fail when agy calls them. */
export function isHiddenFromAgy(name: string): boolean {
  return name.startsWith("voice_")
}

const ALWAYS_LOAD_META = "antigravity/alwaysLoad"
const SUMMARY_MAX_CHARS = 2400

/**
 * A short, model-facing summary of OpenCode's Code Mode catalog (the `oc`
 * server's `instructions`). Returns undefined when the text has no catalog.
 */
export function summarizeCodeModeCatalog(instructions: string): string | undefined {
  const lines = instructions.split(/\r?\n/)
  const start = lines.findIndex((l) => /^##\s+Code Mode tools/i.test(l))
  if (start < 0) return undefined

  const namespaces: string[] = []
  const shown: string[] = []
  for (const line of lines.slice(start + 1)) {
    if (/^#{1,2}\s/.test(line)) break
    const ns = /^- ([A-Za-z0-9_.-]+) \((\d+) tools?(?:, [^)]*)?\)(?:\s*\/\/\s*(.*))?$/.exec(line)
    if (ns) {
      const [, name, count, note] = ns
      const hint = note ? ` — ${note.split(/[.。]/)[0]!.trim()}` : ""
      namespaces.push(Number(count) > 1 ? `${name} (${count})${hint}` : `${name}${hint}`)
      continue
    }
    const sig = /^\s+- (tools\.[A-Za-z0-9_.\[\]"'-]+)\(/.exec(line)
    if (sig) shown.push(sig[1]!)
  }
  if (namespaces.length === 0) return undefined

  const parts = [
    "OpenCode Code Mode catalog (summary; the full catalog with signatures is this server's instructions, saved by agy as mcp/oc/instructions.md):",
    `Namespaces: ${namespaces.join("; ")}.`,
  ]
  if (shown.length > 0) parts.push(`Signatures shown in the catalog: ${shown.join(", ")}.`)
  parts.push(
    "Namespaces marked with a count but no signatures (MCP servers such as 7si, colab, browse) are found with `await search({ query, namespace, detail: \"full\" })` inside execute; then call the returned `path` exactly.",
    "OpenCode tasks, sessions and worktrees are under `tools.opencode` (for example `tools.opencode.task_create`, `task_tree`, `task_send`, `task_read`).",
  )
  let text = parts.join("\n")
  if (text.length > SUMMARY_MAX_CHARS) text = `${text.slice(0, SUMMARY_MAX_CHARS - 1)}…`
  return text
}

/**
 * Adjusts one JSON-RPC response from OpenCode's `oc` MCP server before agy
 * sees it. `catalog` is the summary built from the session's `initialize`.
 */
export function adaptOcResponseForAgy(response: unknown, method: string, catalog: string | undefined): unknown {
  if (method !== "tools/list") return response
  const res = response as { result?: { tools?: unknown } } | undefined
  const list = res?.result?.tools
  if (!Array.isArray(list)) return response
  const tools = list
    .filter((t) => !(t && typeof t === "object" && isHiddenFromAgy(String((t as { name?: unknown }).name ?? ""))))
    .map((t) => {
      if (!t || typeof t !== "object" || (t as { name?: unknown }).name !== "execute") return t
      const tool = t as { description?: unknown; _meta?: Record<string, unknown> }
      const description = typeof tool.description === "string" ? tool.description : ""
      return {
        ...tool,
        description: catalog ? `${description}\n\n${catalog}` : description,
        _meta: { ...(tool._meta ?? {}), [ALWAYS_LOAD_META]: true },
      }
    })
  return { ...res, result: { ...res!.result, tools } }
}
