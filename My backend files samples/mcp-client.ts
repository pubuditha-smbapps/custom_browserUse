/**
 * mcp-client.ts
 *
 * Typed MCP client for the Browser Use local MCP server.
 *
 * The Browser Use MCP server is spawned as a child process via stdio:
 *   uvx --from 'browser-use[cli]' browser-use --mcp
 *
 * We connect using the @modelcontextprotocol/sdk StdioClientTransport.
 * Each BrowserUseMcpClient instance owns one child process; callers should
 * call close() when done. The parallel orchestrator creates one client per
 * concurrent task slot.
 *
 * Exposed tools (mapped from Browser Use MCP spec):
 *   navigate(url)              → browser_navigate
 *   getState(screenshot?)      → browser_get_state
 *   extractContent(goal)       → browser_extract_content
 *   click(index)               → browser_click
 *   type(index, text)          → browser_type
 *   scroll(direction, amount?) → browser_scroll
 *   goBack()                   → browser_go_back
 *   runAgentTask(task)         → retry_with_browser_use_agent
 *   closeSession(id?)          → browser_close_session
 *   closeAll()                 → browser_close_all
 */

import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { config } from "./config.js";

// ---------------------------------------------------------------------------
// Types returned by MCP tool calls
// ---------------------------------------------------------------------------

export interface BrowserState {
  /** Current page URL */
  url: string;
  /** Page title */
  title: string;
  /** Serialised interactive elements list from Browser Use */
  elements: string;
  /** Base-64 encoded PNG screenshot (only when requested) */
  screenshot?: string;
}

export interface AgentTaskResult {
  /** Full text trace of steps taken by the Browser Use agent */
  output: string;
  /** Whether the agent considers the task completed successfully */
  success: boolean;
}

// ---------------------------------------------------------------------------
// BrowserUseMcpClient
// ---------------------------------------------------------------------------

export class BrowserUseMcpClient {
  private client: Client;
  private transport: StdioClientTransport;
  private connected = false;

  constructor(transport: StdioClientTransport, client: Client) {
    this.transport = transport;
    this.client = client;
  }

  // ── Core control ──────────────────────────────────────────────────────────

  /** Navigate to a URL and wait for page load. */
  async navigate(url: string): Promise<string> {
    const result = await this.callTool("browser_navigate", { url });
    return extractText(result);
  }

  /**
   * Get the current page state: URL, title, interactive elements list,
   * and optionally a base-64 screenshot.
   */
  async getState(includeScreenshot = false): Promise<BrowserState> {
    const result = await this.callTool("browser_get_state", {
      include_screenshot: includeScreenshot,
    });
    return parseStateResult(extractText(result));
  }

  /**
   * Ask Browser Use to extract structured content from the current page.
   * `goal` should describe what to extract in plain English.
   * Returns raw text; callers parse it with their own Zod schema + LLM.
   */
  async extractContent(goal: string): Promise<string> {
    const result = await this.callTool("browser_extract_content", { goal });
    return extractText(result);
  }

  /** Click on an interactive element by its Browser Use index number. */
  async click(index: number): Promise<string> {
    const result = await this.callTool("browser_click", { index });
    return extractText(result);
  }

  /** Type text into an element identified by index. */
  async type(index: number, text: string): Promise<string> {
    const result = await this.callTool("browser_type", { index, text });
    return extractText(result);
  }

  /** Scroll the page. direction: 'up' | 'down', amount: pixels (default 300). */
  async scroll(direction: "up" | "down", amount = 300): Promise<string> {
    const result = await this.callTool("browser_scroll", { direction, amount });
    return extractText(result);
  }

  /** Navigate back in browser history. */
  async goBack(): Promise<string> {
    const result = await this.callTool("browser_go_back", {});
    return extractText(result);
  }

  // ── Autonomous agent ──────────────────────────────────────────────────────

  /**
   * Run a full autonomous browser task using the Browser Use AI agent.
   * The agent will plan, navigate, fill forms, click elements and retry as needed.
   *
   * `task` should be the complete natural-language goal including:
   *   - Start URLs
   *   - Login credentials (if needed)
   *   - What to do / verify
   *   - What NOT to do (skipped roles / restricted routes)
   *
   * Returns the full execution trace as text plus a success flag.
   */
  async runAgentTask(task: string): Promise<AgentTaskResult> {
    const model = process.env.BROWSER_USE_LLM_MODEL || "gemini-3.1-flash-lite";
    const result = await this.callTool("retry_with_browser_use_agent", { task, model });
    const text = extractText(result);
    // Browser Use returns a text trace. We infer success from the absence of
    // a failure indicator in the last line.
    const lastLine = text.split("\n").filter(Boolean).pop() ?? "";
    const success =
      /success|completed|done|finished/i.test(lastLine) &&
      !/fail|error|could not|unable/i.test(lastLine);
    return { output: text, success };
  }

  // ── Session management ─────────────────────────────────────────────────────

  /** Close a specific browser session by ID (omit to close the current one). */
  async closeSession(sessionId?: string): Promise<void> {
    if (sessionId) {
      await this.callTool("browser_close_session", { session_id: sessionId });
    } else {
      await this.callTool("browser_close_all", {});
    }
  }

  /** Close all active browser sessions managed by this MCP process. */
  async closeAll(): Promise<void> {
    await this.callTool("browser_close_all", {}).catch(() => {
      // Non-fatal — process may already be shutting down.
    });
  }

  // ── Connection lifecycle ───────────────────────────────────────────────────

  /** Close the MCP transport (kills the child process). */
  async close(): Promise<void> {
    try {
      await this.closeAll();
    } catch {
      // ignore
    }
    try {
      await this.transport.close();
    } catch {
      // ignore
    }
    this.connected = false;
  }

  // ── Internal ──────────────────────────────────────────────────────────────

  private async callTool(
    name: string,
    args: Record<string, unknown>
  ): Promise<unknown> {
    if (!this.connected) {
      throw new Error(`[mcp-client] not connected — call createMcpClient() first`);
    }

    console.log(`\n================ MCP REQUEST ================`);
    console.log(`[mcp-client] Sending to browser-use: Tool=${name}`);
    console.log(`[mcp-client] Args:`, JSON.stringify(args, null, 2));
    console.log(`=============================================\n`);

    try {
      // Browser-use agent tasks can take several minutes. Set a 10-minute timeout.
      const result = await this.client.callTool(
        { name, arguments: args },
        undefined,
        { timeout: 600000 }
      );

      console.log(`\n================ MCP RESPONSE ===============`);
      console.log(`[mcp-client] Received from browser-use: Tool=${name}`);
      console.log(`[mcp-client] Result:`, JSON.stringify(result, null, 2).substring(0, 1000) + (JSON.stringify(result).length > 1000 ? "\n... [truncated]" : ""));
      console.log(`=============================================\n`);

      return result;
    } catch (err) {
      console.error(`\n================ MCP ERROR ==================`);
      console.error(`[mcp-client] Error calling browser-use tool ${name}:`, err);
      console.error(`=============================================\n`);
      throw err;
    }
  }

  /** @internal Called by createMcpClient after transport.start(). */
  _markConnected(): void {
    this.connected = true;
  }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

/**
 * Spawn a Browser Use MCP server process and return a connected client.
 * Each call creates a fresh child process. The caller must call client.close()
 * when done to avoid zombie processes.
 */
export async function createMcpClient(): Promise<BrowserUseMcpClient> {
  const isLocal = !!config.BROWSER_USE_LOCAL_PATH;

  // Use "uv" for local execution, or the configured uvx path for remote package execution.
  // If uv is not in PATH, the user can override BROWSER_USE_UVX_PATH to point to the `uv` executable directory 
  // since `uv` and `uvx` usually sit next to each other.
  const cmd = isLocal
    ? (config.BROWSER_USE_UVX_PATH.toLowerCase().endsWith("uvx.exe")
      ? config.BROWSER_USE_UVX_PATH.replace(/uvx\.exe$/i, "uv.exe")
      : config.BROWSER_USE_UVX_PATH.replace(/uvx$/i, "uv"))
    : config.BROWSER_USE_UVX_PATH;

  const args = isLocal
    ? ["run", "--frozen", "--no-sync", "browser-use", "--mcp"]
    : ["--from", "browser-use[cli]", "browser-use", "--mcp"];

  if (!config.BROWSER_USE_HEADLESS) {
    args.push("--headed");
  }

  // Build env for the child process.
  // Browser Use natively supports Gemini models when model name is gemini-* or google/gemini-*
  const childEnv: Record<string, string> = {
    GOOGLE_API_KEY: config.GOOGLE_API_KEY,
    GEMINI_API_KEY: config.GOOGLE_API_KEY,
    GOOGLE_GENERATIVE_AI_API_KEY: config.GOOGLE_GENERATIVE_AI_API_KEY || config.GOOGLE_API_KEY,
    BROWSER_USE_LLM_MODEL: config.LLM_MODEL,
    BROWSER_USE_HEADLESS: config.BROWSER_USE_HEADLESS ? "true" : "false",
    // Propagate any OPENAI or ANTHROPIC keys already in the environment.
    ...(process.env.OPENAI_API_KEY ? { OPENAI_API_KEY: process.env.OPENAI_API_KEY } : {}),
    ...(process.env.ANTHROPIC_API_KEY ? { ANTHROPIC_API_KEY: process.env.ANTHROPIC_API_KEY } : {}),
    // Required for Browser Use to locate Python packages.
    PATH: process.env.PATH ?? "",
  };

  const transport = new StdioClientTransport({
    command: cmd,
    args,
    env: childEnv,
    cwd: isLocal ? config.BROWSER_USE_LOCAL_PATH : undefined,
    // Inherit stderr so crashes are printed to our terminal
    stderr: "inherit",
  });

  const mcpClient = new Client(
    { name: "fp-explorer", version: "1.0.0" },
    { capabilities: {} }
  );

  await mcpClient.connect(transport);

  const client = new BrowserUseMcpClient(transport, mcpClient);
  client._markConnected();

  return client;
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

function extractText(result: unknown): string {
  if (typeof result === "string") return result;
  if (result && typeof result === "object") {
    // MCP CallToolResult: { content: [{ type: "text", text: "..." }] }
    const r = result as { content?: Array<{ type: string; text?: string }> };
    const texts = (r.content ?? [])
      .filter((c) => c.type === "text")
      .map((c) => c.text ?? "");
    return texts.join("\n");
  }
  return String(result);
}

/**
 * Parse the text output of browser_get_state into a BrowserState.
 * Browser Use returns something like:
 *   URL: https://example.com
 *   Title: Example Domain
 *   Interactive elements:
 *   [1] LINK "More information" href=/info
 *   ...
 * We extract the known fields and keep the rest as `elements`.
 */
function parseStateResult(text: string): BrowserState {
  const lines = text.split("\n");

  let url = "";
  let title = "";
  let screenshot: string | undefined;
  const elementLines: string[] = [];
  let inElements = false;
  let inScreenshot = false;
  const screenshotParts: string[] = [];

  for (const line of lines) {
    if (line.startsWith("URL:")) {
      url = line.slice(4).trim();
    } else if (line.startsWith("Title:")) {
      title = line.slice(6).trim();
    } else if (line.startsWith("Screenshot:") || line.startsWith("screenshot:")) {
      inScreenshot = true;
      const inline = line.includes(":") ? line.split(":").slice(1).join(":").trim() : "";
      if (inline) screenshotParts.push(inline);
    } else if (inScreenshot) {
      // Base-64 is typically one long line; stop if we see another key
      if (/^[A-Za-z]+:/.test(line)) {
        inScreenshot = false;
        screenshot = screenshotParts.join("");
      } else {
        screenshotParts.push(line.trim());
      }
    } else if (/interactive elements/i.test(line)) {
      inElements = true;
    } else if (inElements) {
      elementLines.push(line);
    }
  }

  if (inScreenshot && screenshotParts.length) {
    screenshot = screenshotParts.join("");
  }

  return {
    url: url || "unknown",
    title: title || "unknown",
    elements: elementLines.join("\n"),
    screenshot: screenshot || undefined,
  };
}
