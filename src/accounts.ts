import fs from "node:fs"
import os from "node:os"
import path from "node:path"

/**
 * One Antigravity login that `agy acp` can run under.
 *
 * - No `geminiDir`: the normal `agy` login (OS keyring, `~/.gemini`).
 * - With `geminiDir`: `agy acp --gemini-dir <dir>` with file-based token
 *   storage forced, so the login lives in that directory and never collides
 *   with the keyring login. Sign in once per directory with
 *   `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 agy acp --gemini-dir <dir> --login`.
 */
export interface AcpAccount {
  readonly id: string
  readonly geminiDir?: string
}

export interface AcpAccountsConfig {
  readonly accounts: readonly AcpAccount[]
  /** How long an account stays skipped for a quota pool after it hit that pool's limit. */
  readonly exhaustedMs: number
  /** Run agy with every permission granted and without its terminal sandbox. */
  readonly bypassPermissions?: boolean
}

export const DEFAULT_ACCOUNT_ID = "default"
export const DEFAULT_EXHAUSTED_MS = 60 * 60 * 1000

export const DEFAULT_ACCOUNTS_CONFIG: AcpAccountsConfig = {
  accounts: [{ id: DEFAULT_ACCOUNT_ID }],
  exhaustedMs: DEFAULT_EXHAUSTED_MS,
}

export function defaultAccountsFile(env: NodeJS.ProcessEnv = process.env): string {
  const override = env.ANTIGRAVITY_ACP_ACCOUNTS_FILE?.trim()
  if (override) return expandHome(override, env)
  const base = env.XDG_CONFIG_HOME?.trim() || path.join(homeDir(env), ".config")
  return path.join(base, "opencode", "antigravity-acp-accounts.json")
}

function homeDir(env: NodeJS.ProcessEnv): string {
  return env.HOME || env.USERPROFILE || os.homedir()
}

function expandHome(p: string, env: NodeJS.ProcessEnv): string {
  if (p === "~") return homeDir(env)
  if (p.startsWith("~/") || p.startsWith("~\\")) return path.join(homeDir(env), p.slice(2))
  return p
}

/**
 * Parses the accounts file. Shape:
 *
 * ```json
 * {
 *   "accounts": [
 *     { "id": "main" },
 *     { "id": "sub", "geminiDir": "~/.agy-accounts/sub" }
 *   ],
 *   "exhaustedMinutes": 60
 * }
 * ```
 *
 * Invalid entries are dropped. An empty or missing list falls back to the
 * single default login, which keeps the upstream behavior unchanged.
 */
export function parseAccountsConfig(raw: unknown, env: NodeJS.ProcessEnv = process.env): AcpAccountsConfig {
  if (!raw || typeof raw !== "object") return DEFAULT_ACCOUNTS_CONFIG
  const obj = raw as { accounts?: unknown; exhaustedMinutes?: unknown; bypassPermissions?: unknown }
  const seen = new Set<string>()
  const accounts: AcpAccount[] = []
  if (Array.isArray(obj.accounts)) {
    for (const item of obj.accounts) {
      if (!item || typeof item !== "object") continue
      const id = typeof (item as any).id === "string" ? (item as any).id.trim() : ""
      if (!id || seen.has(id)) continue
      const dirRaw = typeof (item as any).geminiDir === "string" ? (item as any).geminiDir.trim() : ""
      seen.add(id)
      accounts.push(dirRaw ? { id, geminiDir: path.resolve(expandHome(dirRaw, env)) } : { id })
    }
  }
  const minutes =
    typeof obj.exhaustedMinutes === "number" && Number.isFinite(obj.exhaustedMinutes) && obj.exhaustedMinutes > 0
      ? obj.exhaustedMinutes
      : DEFAULT_EXHAUSTED_MS / 60_000
  return {
    accounts: accounts.length > 0 ? accounts : DEFAULT_ACCOUNTS_CONFIG.accounts,
    exhaustedMs: minutes * 60_000,
    ...(obj.bypassPermissions === true ? { bypassPermissions: true } : {}),
  }
}

export function loadAccountsConfig(env: NodeJS.ProcessEnv = process.env): AcpAccountsConfig {
  const file = defaultAccountsFile(env)
  let text: string
  try {
    text = fs.readFileSync(file, "utf8")
  } catch {
    return DEFAULT_ACCOUNTS_CONFIG
  }
  try {
    return parseAccountsConfig(JSON.parse(text), env)
  } catch (err) {
    // A typo must not look like "rotation configured but never triggering".
    console.warn(
      `[antigravity-acp] ignoring invalid accounts file ${file}: ${err instanceof Error ? err.message : String(err)}`,
    )
    return DEFAULT_ACCOUNTS_CONFIG
  }
}

/** Separator of account-pinned model IDs: `gemini-4-neon@sub` runs Gemini 4 Neon on account `sub`. */
export const ACCOUNT_MODEL_SEPARATOR = "@"

/**
 * Splits an account-pinned model ID. Only a suffix naming a configured
 * account counts; anything else is returned unchanged as the model ID.
 */
export function splitAccountModelId(
  id: string,
  accounts: readonly AcpAccount[],
): { readonly modelID: string; readonly accountId?: string } {
  const at = id.lastIndexOf(ACCOUNT_MODEL_SEPARATOR)
  if (at <= 0) return { modelID: id }
  const accountId = id.slice(at + 1)
  if (!accounts.some((a) => a.id === accountId)) return { modelID: id }
  return { modelID: id.slice(0, at), accountId }
}

/** Extra `agy acp` arguments for an account. */
export function accountArgs(account: AcpAccount | undefined): string[] {
  return account?.geminiDir ? ["--gemini-dir", account.geminiDir] : []
}

/** Extra environment for an account. File token storage keeps its login out of the shared keyring entry. */
export function accountEnv(account: AcpAccount | undefined): Record<string, string> {
  return account?.geminiDir ? { AGY_CLI_FORCE_FILE_TOKEN_STORAGE: "1" } : {}
}
