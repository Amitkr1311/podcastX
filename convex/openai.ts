import { action } from "./_generated/server";
import { v } from "convex/values";
import { DeepgramClient } from "@deepgram/sdk";
import { buildConversationRewriteMessages } from "./prompt";

if (!process.env.DEEPGRAM_API_KEY) {
  console.warn(
    "DEEPGRAM_API_KEY is not set - set it in your Convex env vars or .env.local",
  );
}

const IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell";
const CHAT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";

const hasCloudflareCredentials = Boolean(
  process.env.CLOUDFLARE_ACCOUNT_ID && process.env.CLOUDFLARE_API_TOKEN,
);

if (!hasCloudflareCredentials) {
  console.warn(
    "CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN is not set - thumbnails will fail and topics will not be rewritten as a conversation",
  );
}

/**
 * Small helper: request with retry/backoff for 429s
 */
async function withRetry<T>(
  fn: () => Promise<T>,
  maxTries = 3,
  baseDelayMs = 500,
): Promise<T> {
  let attempt = 0;
  while (true) {
    try {
      return await fn();
    } catch (err: any) {
      attempt++;
      const status = err?.status || err?.statusCode || err?.code;
      if (
        (status === 429 ||
          err?.message?.toLowerCase().includes("quota") ||
          err?.message?.toLowerCase().includes("rate limit")) &&
        attempt < maxTries
      ) {
        const wait = baseDelayMs * Math.pow(2, attempt - 1);
        await new Promise((r) => setTimeout(r, wait));
        continue;
      }

      const e = new Error(
        `Request failed${status ? ` (status: ${status})` : ""}: ${err?.message ?? err}`,
      );
      // @ts-ignore
      e.cause = err;
      throw e;
    }
  }
}

/**
 * Convert an ArrayBuffer or Uint8Array to base64 string
 */
function arrayBufferToBase64(buffer: ArrayBuffer | Uint8Array) {
  const bytes = new Uint8Array(buffer);
  // Encode in slices to keep memory low for long audio. The slice size must be a
  // multiple of 3 so that padding only appears at the end.
  const sliceSize = 3 * 8192;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += sliceSize) {
    const slice = Array.from(bytes.subarray(i, i + sliceSize));
    parts.push(btoa(String.fromCharCode.apply(null, slice)));
  }
  return parts.join("");
}

/**
 * Run a model on Cloudflare Workers AI and return its `result`.
 */
async function runWorkersAI<T>(
  model: string,
  body: Record<string, unknown>,
  timeoutMs: number,
): Promise<T> {
  const response = await fetch(
    `https://api.cloudflare.com/client/v4/accounts/${process.env.CLOUDFLARE_ACCOUNT_ID}/ai/run/${model}`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.CLOUDFLARE_API_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    },
  );

  const data = (await response.json().catch(() => null)) as {
    success?: boolean;
    result?: T;
    errors?: { message?: string }[];
  } | null;

  if (!response.ok || !data?.success || !data.result) {
    const details = data?.errors?.map((error) => error.message).join("; ");
    throw Object.assign(
      new Error(`Cloudflare Workers AI error: ${details || response.statusText}`),
      { status: response.status },
    );
  }

  return data.result;
}

function concatUint8Arrays(chunks: Uint8Array[]) {
  const totalLength = chunks.reduce((acc, chunk) => acc + chunk.length, 0);
  const result = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}

/**
 * Map voice names to Deepgram Aura voices
 */
const voiceMap: Record<string, string> = {
  alloy: "aura-2-athena-en",
  echo: "aura-2-draco-en",
  fable: "aura-2-cora-en",
  nova: "aura-2-pluto-en",
  onyx: "aura-2-vesta-en",
  shimmer: "aura-2-orpheus-en",
};

const voicePairMap: Record<string, string> = {
  alloy: "echo",
  echo: "alloy",
  fable: "onyx",
  onyx: "fable",
  nova: "shimmer",
  shimmer: "nova",
};

type Speaker = "A" | "B";
type ConversationTurn = {
  speaker: Speaker;
  text: string;
};

const MAX_TTS_CONCURRENCY = 3;
// Deepgram rejects requests over 2000 characters with a 413.
const MAX_TTS_CHARS = 1900;
// The audio is returned to the client as base64, and Convex caps return values
// at 16 MiB. Refuse oversized input before spending any Deepgram credit.
const MAX_INPUT_CHARS = 20000;
// buildConversationRewriteMessages only sends this many characters to the model.
// Longer input is read as written so that nothing is dropped.
const MAX_REWRITE_INPUT_CHARS = 5000;

// Labels that always mean "someone is speaking", e.g. "Host", "Guest 2",
// "Speaker A", "Host (Alex)".
const ROLE_LABEL =
  "(?:co-?host|host|guest|speaker|interviewer|interviewee|moderator|narrator)(?:\\s+(?:[a-z]|\\d{1,2}))?(?:\\s*\\([^)\\n]{1,40}\\))?";
const ROLE_LINE = new RegExp(`^(${ROLE_LABEL})\\s*:\\s*(.*)$`, "i");
const INLINE_ROLE = new RegExp(
  `([.!?…]["')\\]]*)[ \\t]+(?=${ROLE_LABEL}\\s*:)`,
  "gi",
);
// Up to three words before a colon might be a speaker name, e.g. "Alex: hi".
const NAME_LINE =
  /^([A-Za-z][\w.'-]*(?:[ \t]+[\w.'()-]+){0,2})[ \t]*:(?:[ \t]+(.*))?$/;

const ABBREVIATION_END = /(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|e\.g|i\.e)\.$/i;

function getCompanionVoice(voice: string) {
  return voicePairMap[voice] ?? "echo";
}

function cleanSpeechText(text: string) {
  const normalized = text.replace(/\s+/g, " ").trim();
  const withoutRole = (normalized.match(ROLE_LINE)?.[2] ?? normalized).trim();
  if (!withoutRole) return "";
  if (/[.!?…]["')\]]*$/.test(withoutRole)) return withoutRole;
  return `${withoutRole}.`;
}

/**
 * Split text into pieces of at most maxChars, preferring sentence boundaries,
 * then word boundaries, then a hard cut.
 */
function splitForTTS(text: string, maxChars = MAX_TTS_CHARS): string[] {
  if (text.length <= maxChars) return [text];

  const units = splitSentences(text)
    .flatMap((sentence) =>
      sentence.length <= maxChars ? [sentence] : sentence.split(" "),
    )
    .flatMap((unit) => {
      const parts: string[] = [];
      for (let i = 0; i < unit.length; i += maxChars) {
        parts.push(unit.slice(i, i + maxChars));
      }
      return parts;
    });

  const pieces: string[] = [];
  let current = "";
  for (const unit of units) {
    if (current && current.length + 1 + unit.length > maxChars) {
      pieces.push(current);
      current = unit;
    } else {
      current = current ? `${current} ${unit}` : unit;
    }
  }
  if (current) pieces.push(current);
  return pieces;
}

function normalizeConversationTurns(turns: ConversationTurn[]) {
  const normalized = turns
    .map((turn) => ({ speaker: turn.speaker, text: cleanSpeechText(turn.text) }))
    .filter((turn) => turn.text.length > 0);

  if (normalized.length === 1) {
    normalized.push({
      speaker: "B",
      text: "That is a great point. Could you explain that a bit more?",
    });
  }

  return normalized.flatMap((turn) =>
    splitForTTS(turn.text).map((text) => ({ speaker: turn.speaker, text })),
  );
}

function chooseSpeakerForLabel(
  label: string,
  speakerMap: Map<string, Speaker>,
): Speaker {
  const existing = speakerMap.get(label);
  if (existing) return existing;

  const taken = new Set(speakerMap.values());
  let preferred: Speaker = taken.has("A") ? "B" : "A";
  if (/^guest\b/.test(label) || /^speaker (?:b|2)\b/.test(label)) {
    preferred = "B";
  } else if (/^host\b/.test(label) || /^speaker (?:a|1)\b/.test(label)) {
    preferred = "A";
  }

  // Give a new speaker the unused voice when there still is one.
  const other: Speaker = preferred === "A" ? "B" : "A";
  const speaker = taken.has(preferred) && !taken.has(other) ? other : preferred;

  speakerMap.set(label, speaker);
  return speaker;
}

function parseTurnsFromLabeledInput(input: string): ConversationTurn[] {
  const lines = input
    .trim()
    .replace(/^\s*["']|["']\s*$/g, "")
    // Put "Host: Hi. Guest: Hello." style scripts on separate lines.
    .replace(INLINE_ROLE, "$1\n")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const role = line.match(ROLE_LINE);
      const match = role ?? line.match(NAME_LINE);
      return {
        line,
        isRole: Boolean(role),
        label: match?.[1].toLowerCase().replace(/\s+/g, " "),
        text: match?.[2] ?? "",
      };
    });

  const counts = new Map<string, number>();
  const roles = new Set<string>();
  for (const { label, isRole } of lines) {
    if (!label) continue;
    counts.set(label, (counts.get(label) ?? 0) + 1);
    if (isRole) roles.add(label);
  }

  // Ordinary prose also contains "Some words: ...", so a non-role label only
  // counts as a speaker if it repeats or the text is clearly a two-person script.
  const isTwoPersonScript = counts.size <= 2 && Boolean(lines[0]?.label);
  const isSpeaker = (label: string) =>
    roles.has(label) || counts.get(label)! >= 2 || isTwoPersonScript;

  const speakers = Array.from(counts.keys()).filter(isSpeaker);
  if (roles.size === 0 && speakers.length < 2) return [];

  const speakerMap = new Map<string, Speaker>();
  const turns: ConversationTurn[] = [];
  let labeledTurns = 0;

  for (const { line, label, text } of lines) {
    if (label && isSpeaker(label)) {
      turns.push({ speaker: chooseSpeakerForLabel(label, speakerMap), text });
      labeledTurns++;
    } else if (turns.length > 0) {
      const last = turns[turns.length - 1];
      last.text = `${last.text} ${line}`.trim();
    } else {
      // Text before the first label, such as a title or intro.
      turns.push({ speaker: "A", text: line });
    }
  }

  if (labeledTurns < 2) return [];
  return normalizeConversationTurns(turns);
}

function splitSentences(input: string) {
  const normalized = input.replace(/\s+/g, " ").trim();
  if (!normalized) return [];

  // Only break where whitespace follows the punctuation, so "3.5" and
  // "Node.js" stay intact.
  const sentences: string[] = [];
  for (const part of normalized.split(/(?<=[.!?…]["')\]]*)\s+/)) {
    const previous = sentences[sentences.length - 1];
    if (previous && ABBREVIATION_END.test(previous)) {
      sentences[sentences.length - 1] = `${previous} ${part}`;
    } else {
      sentences.push(part);
    }
  }
  return sentences;
}

function createFallbackConversation(input: string): ConversationTurn[] {
  const sentences = splitSentences(input);
  if (sentences.length === 0) return [];

  const turns: ConversationTurn[] = [];
  let chunk = "";
  let chunkWords = 0;
  const maxWordsPerTurn = 28;

  for (const sentence of sentences) {
    const words = sentence.split(/\s+/).length;

    if (chunk && chunkWords + words > maxWordsPerTurn) {
      turns.push({
        speaker: turns.length % 2 === 0 ? "A" : "B",
        text: chunk,
      });
      chunk = sentence;
      chunkWords = words;
    } else {
      chunk = chunk ? `${chunk} ${sentence}` : sentence;
      chunkWords += words;
    }
  }

  if (chunk) {
    turns.push({
      speaker: turns.length % 2 === 0 ? "A" : "B",
      text: chunk,
    });
  }

  if (turns.length < 2) {
    turns.push({
      speaker: "B",
      text: "Interesting. What is the key takeaway for listeners?",
    });
  }

  return normalizeConversationTurns(turns);
}

function parseRewrittenConversation(raw: string): ConversationTurn[] {
  const cleaned = raw
    .trim()
    .replace(/^```json/i, "")
    .replace(/^```/, "")
    .replace(/```$/, "")
    .trim();

  const parsed = JSON.parse(cleaned) as {
    turns?: { speaker?: string; text?: string }[];
  };

  if (!parsed.turns || !Array.isArray(parsed.turns)) {
    return [];
  }

  const toSpeaker = (speaker: string | undefined, index: number): Speaker => {
    if (speaker?.toUpperCase() === "B") return "B";
    if (speaker?.toUpperCase() === "A") return "A";
    return index % 2 === 0 ? "A" : "B";
  };

  const turns: ConversationTurn[] = parsed.turns
    .map((turn, index) => ({
      speaker: toSpeaker(turn.speaker, index),
      text: turn.text ?? "",
    }))
    .filter((turn) => turn.text.trim().length > 0);

  return normalizeConversationTurns(turns);
}

const CONVERSATION_SCHEMA = {
  type: "object",
  properties: {
    turns: {
      type: "array",
      items: {
        type: "object",
        properties: {
          speaker: { type: "string", enum: ["A", "B"] },
          text: { type: "string" },
        },
        required: ["speaker", "text"],
      },
    },
  },
  required: ["turns"],
};

async function rewriteToConversation(input: string): Promise<ConversationTurn[]> {
  if (!hasCloudflareCredentials) return [];
  if (input.length > MAX_REWRITE_INPUT_CHARS) return [];

  try {
    const { response } = await withRetry(
      () =>
        runWorkersAI<{ response?: unknown }>(
          CHAT_MODEL,
          {
            messages: buildConversationRewriteMessages(input),
            temperature: 0.8,
            max_tokens: 4000,
            response_format: {
              type: "json_schema",
              json_schema: CONVERSATION_SCHEMA,
            },
          },
          60_000,
        ),
      2,
      400,
    );

    if (!response) return [];
    // JSON mode returns a parsed object, but fall back to text just in case.
    return parseRewrittenConversation(
      typeof response === "string" ? response : JSON.stringify(response),
    );
  } catch (error) {
    console.warn("Conversation rewrite failed, using fallback mode:", error);
    return [];
  }
}

async function buildConversationTurns(input: string): Promise<ConversationTurn[]> {
  const labeledTurns = parseTurnsFromLabeledInput(input);
  if (labeledTurns.length >= 2) return labeledTurns;

  const rewrittenTurns = await rewriteToConversation(input);
  if (rewrittenTurns.length >= 2) return rewrittenTurns;

  return createFallbackConversation(input);
}

async function generateConversationalDeepgramTTS(
  input: string,
  voiceA: string,
  voiceB: string,
): Promise<Uint8Array> {
  const turns = await buildConversationTurns(input);

  if (turns.length === 0) {
    return await withRetry(() => generateDeepgramTTS(input, voiceA));
  }

  const chunks = await generateTurnAudiosWithConcurrency(turns, voiceA, voiceB);

  return concatUint8Arrays(chunks);
}

async function generateTurnAudiosWithConcurrency(
  turns: ConversationTurn[],
  voiceA: string,
  voiceB: string,
): Promise<Uint8Array[]> {
  const results = new Array<Uint8Array>(turns.length);
  const workerCount = Math.min(MAX_TTS_CONCURRENCY, turns.length);
  let nextIndex = 0;

  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (true) {
        const currentIndex = nextIndex;
        nextIndex += 1;
        if (currentIndex >= turns.length) break;

        const turn = turns[currentIndex];
        const voice = turn.speaker === "A" ? voiceA : voiceB;

        try {
          results[currentIndex] = await withRetry(() =>
            generateDeepgramTTS(turn.text, voice),
          );
        } catch (error: any) {
          throw new Error(
            `Failed to synthesize turn ${currentIndex + 1}: ${error?.message ?? error}`,
          );
        }
      }
    }),
  );

  return results;
}

export const generateAudioAction = action({
  args: { input: v.string(), voice: v.string(), voiceB: v.optional(v.string()) },
  handler: async (_, { voice, input, voiceB }) => {
    const normalizedInput = input.trim();
    if (!normalizedInput) {
      throw new Error("Input text is empty. Please provide text to generate audio.");
    }

    if (normalizedInput.length > MAX_INPUT_CHARS) {
      throw new Error(
        `Input text is too long (${normalizedInput.length} characters). The limit is ${MAX_INPUT_CHARS}.`,
      );
    }

    if (!process.env.DEEPGRAM_API_KEY) {
      throw new Error(
        "DEEPGRAM_API_KEY missing. Add it to your Convex environment variables.",
      );
    }

    const secondaryVoice =
      voiceB && voiceB !== voice ? voiceB : getCompanionVoice(voice);

    const audioContent = await generateConversationalDeepgramTTS(
      normalizedInput,
      voice,
      secondaryVoice,
    );

    return { base64: arrayBufferToBase64(audioContent), mime: "audio/mpeg" };
  },
});

/**
 * Generate audio using Deepgram TTS
 * uses aura-2-thalia-en or mapped voices
 */
async function generateDeepgramTTS(
  text: string,
  voice: string,
): Promise<Uint8Array> {
  const deepgram = new DeepgramClient();

  const modelId = voiceMap[voice] || "aura-2-orpheus-en";

  const response = await deepgram.speak.v1.audio.generate({
    text,
    model: modelId,
    encoding: "mp3",
  });

  const stream = response.stream();
  if (!stream) {
    throw new Error("Deepgram failed to return a stream.");
  }

  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) chunks.push(value);
  }
  return concatUint8Arrays(chunks);
}

export const generateThumbnailAction = action({
  args: { prompt: v.string() },
  handler: async (_, { prompt }) => {
    if (!hasCloudflareCredentials) {
      throw new Error(
        "CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN missing. Add them to your Convex environment variables.",
      );
    }

    // FLUX.1 schnell returns a base64-encoded JPEG.
    const { image } = await withRetry(() =>
      runWorkersAI<{ image: string }>(IMAGE_MODEL, { prompt }, 90_000),
    );

    return { base64: image, mime: "image/jpeg" };
  },
});
