"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { getHistory, Message, sendMessage } from "@/lib/api";
import Feedback from "./Feedback";
import HomeCard from "./HomeCard";

const SESSION_KEY = "havn-session";

function newSession(): string {
  return "web-" + crypto.randomUUID().replace(/-/g, "");
}

// The session id is all the browser keeps: the chat itself lives on the server.
function storedSession(): string {
  try {
    const saved = localStorage.getItem(SESSION_KEY);
    if (saved && /^web-[0-9a-f]{32}$/.test(saved)) return saved;
  } catch {}
  return startSession();
}

function startSession(): string {
  const id = newSession();
  try {
    localStorage.setItem(SESSION_KEY, id);
  } catch {}
  return id;
}

export default function Chat() {
  const [session, setSession] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const id = storedSession();
    setSession(id);
    getHistory(id).then(setMessages).catch((e: Error) => setError(e.message));
  }, []);

  // Braces matter: an effect's return value is its cleanup, and newer browsers
  // return a Promise from scrollIntoView, which React would then try to call.
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, waiting]);

  async function send(event: FormEvent) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || !session || waiting) return;
    const shown: Message = { id: null, role: "user", segments: [{ type: "text", text }], can_rate: false };
    setMessages((all) => [...all, shown]);
    setDraft("");
    setError(null);
    setWaiting(true);
    try {
      const reply = await sendMessage(session, text, setStatus);
      setMessages((all) => [...all, reply]);
    } catch (e) {
      // Nothing was saved: take the message back so it can be resent as is.
      setMessages((all) => all.filter((m) => m !== shown));
      setDraft(text);
      setError((e as Error).message);
    } finally {
      setWaiting(false);
      setStatus(null);
    }
  }

  function startOver() {
    setSession(startSession());
    setMessages([]);
    setError(null);
  }

  return (
    <main className="chat">
      <header>
        <div>
          <h1>Havn</h1>
          <p>Tell me what you&apos;re looking for in Abuja: area, bedrooms and budget.</p>
        </div>
        <button className="secondary" onClick={startOver} disabled={waiting}>
          New chat
        </button>
      </header>

      <section className="messages" aria-live="polite">
        {messages.map((message, i) => (
          <article key={message.id ?? `pending-${i}`} className={`message ${message.role}`}>
            {message.segments.map((segment, j) =>
              segment.type === "home" ? (
                <HomeCard key={j} home={segment.home} />
              ) : message.role === "assistant" ? (
                <div key={j} className="text">
                  <ReactMarkdown>{segment.text}</ReactMarkdown>
                </div>
              ) : (
                <p key={j} className="text plain">
                  {segment.text}
                </p>
              ),
            )}
            {message.can_rate && message.id !== null && session && (
              <Feedback session={session} messageId={message.id} />
            )}
          </article>
        ))}
        {waiting && <p className="thinking">{status ?? "Looking…"}</p>}
        <div ref={bottom} />
      </section>

      {error && <p className="error">{error}</p>}

      <form onSubmit={send}>
        <input
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="e.g. a 1 bedroom flat in Lugbe under 2 million"
          maxLength={2000}
          autoFocus
        />
        <button type="submit" disabled={waiting || !draft.trim()}>
          Send
        </button>
      </form>
      <p className="note">Chats are saved so we can improve Havn, so please don&apos;t share anything private.</p>
    </main>
  );
}
