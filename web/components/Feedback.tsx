"use client";

import { FormEvent, useEffect, useState } from "react";
import { sendFeedback } from "@/lib/api";

type Choice = "up" | "down" | null;

// The choice is remembered in the browser only so the buttons show it after a
// refresh; the score itself lives in Langfuse. A thumb is sent at once, and a
// comment re-sends it with the reason (the score is replaced, not added to).
export default function Feedback({ session, messageId }: { session: string; messageId: number }) {
  const key = `havn-feedback-${messageId}`;
  const [choice, setChoice] = useState<Choice>(null);
  const [comment, setComment] = useState("");
  const [state, setState] = useState<"idle" | "asking" | "thanks" | "failed">("idle");

  useEffect(() => {
    try {
      const saved = localStorage.getItem(key);
      if (saved === "up" || saved === "down") {
        setChoice(saved);
        setState("thanks");
      }
    } catch {}
  }, [key]);

  async function pick(next: "up" | "down") {
    setChoice(next);
    setState("asking");
    try {
      await sendFeedback(session, messageId, next === "up");
    } catch {
      setState("failed");
      return;
    }
    try {
      localStorage.setItem(key, next);
    } catch {}
  }

  async function explain(event: FormEvent) {
    event.preventDefault();
    if (!choice) return;
    try {
      await sendFeedback(session, messageId, choice === "up", comment.trim());
      setState("thanks");
    } catch {
      setState("failed");
    }
  }

  return (
    <div className="feedback">
      <button aria-label="Helpful" aria-pressed={choice === "up"} onClick={() => pick("up")}>
        👍
      </button>
      <button aria-label="Not helpful" aria-pressed={choice === "down"} onClick={() => pick("down")}>
        👎
      </button>
      {state === "asking" && (
        <form onSubmit={explain}>
          <input
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder={choice === "down" ? "What went wrong? (optional)" : "What helped? (optional)"}
            maxLength={1000}
          />
          <button type="submit" className="secondary">
            Send
          </button>
        </form>
      )}
      {state === "thanks" && <span className="muted">Thanks for the feedback.</span>}
      {state === "failed" && <span className="error">Couldn&apos;t send that, try again.</span>}
    </div>
  );
}
