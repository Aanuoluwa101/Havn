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

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json" },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `Something went wrong (${response.status}).`;
    throw new Error(detail);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const getHistory = (session: string) => call<Message[]>(`/api/sessions/${session}/messages`);

export const sendMessage = (session: string, text: string) =>
  call<Message>(`/api/sessions/${session}/messages`, { method: "POST", body: JSON.stringify({ text }) });

export const sendFeedback = (session: string, messageId: number, helpful: boolean, comment?: string) =>
  call<void>(`/api/sessions/${session}/messages/${messageId}/feedback`, {
    method: "POST",
    body: JSON.stringify({ helpful, comment: comment || null }),
  });
