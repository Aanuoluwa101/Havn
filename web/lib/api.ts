// The shapes havn/api.py sends, and the calls the chat makes.

export type MoveInPart = { label: string; amount: string };

export type Home = {
  ref: string;
  title: string;
  rent: string | null;
  move_in_total: string | null;
  move_in_parts: MoveInPart[];
  video_url: string | null;
  photo_urls: string[];
  summary: string | null;
  heads_up: string[];
  eligibility: string | null;
  not_stated: string[];
};

export type Segment = { type: "text"; text: string } | { type: "home"; home: Home };

export type Message = {
  id: number | null;
  role: "user" | "assistant";
  segments: Segment[];
  can_rate: boolean;
};

async function failure(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null);
  return new Error(typeof body?.detail === "string" ? body.detail : `Something went wrong (${response.status}).`);
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, headers: { "Content-Type": "application/json" } });
  if (!response.ok) throw await failure(response);
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const getHistory = (session: string) => call<Message[]>(`/api/sessions/${session}/messages`);

// The reply streams as one JSON event a line: statuses while tools run, then the message.
export async function sendMessage(session: string, text: string, onStatus: (text: string) => void): Promise<Message> {
  const response = await fetch(`/api/sessions/${session}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok || !response.body) throw await failure(response);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (pending + value).split("\n");
    pending = lines.pop() ?? "";
    for (const line of lines.filter((l) => l.trim())) {
      const event = JSON.parse(line);
      if (event.type === "status") onStatus(event.text);
      else if (event.type === "message") return event.message as Message;
      else if (event.type === "error") throw new Error(event.detail);
    }
  }
  throw new Error("The reply was cut off. Please try again.");
}

export const sendFeedback = (session: string, messageId: number, helpful: boolean, comment?: string) =>
  call<void>(`/api/sessions/${session}/messages/${messageId}/feedback`, {
    method: "POST",
    body: JSON.stringify({ helpful, comment: comment || null }),
  });
