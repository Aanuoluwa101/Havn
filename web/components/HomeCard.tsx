import type { Home } from "@/lib/api";

// Every figure here was built in Python from the listing row (havn/cards.py);
// this component only lays it out, in the order agreed for cards.
export default function HomeCard({ home }: { home: Home }) {
  return (
    <div className="card">
      <h3>
        {home.ref} · {home.title}
      </h3>
      <dl className="fees">
        <dt>Rent/year</dt>
        <dd>{home.rent ?? "not stated"}</dd>
        <dt>Move-in total</dt>
        <dd>{home.move_in_total ?? "not stated"}</dd>
      </dl>
      {home.move_in_parts.length > 0 && (
        <ul className="parts">
          {home.move_in_parts.map((part) => (
            <li key={part.label}>
              {part.label} <span>{part.amount}</span>
            </li>
          ))}
        </ul>
      )}
      {home.video_url ? (
        <video src={home.video_url} controls preload="metadata" />
      ) : (
        home.photo_urls.length > 0 && (
          <div className="photos">
            {home.photo_urls.map((url, i) => (
              <img key={url} src={url} alt={`${home.ref} photo ${i + 1}`} />
            ))}
          </div>
        )
      )}
      {home.summary && <p>{home.summary}</p>}
      {home.heads_up.length > 0 && (
        <div className="heads-up">
          <strong>Heads-up:</strong>
          <ul>
            {home.heads_up.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </div>
      )}
      {home.eligibility && (
        <p>
          <strong>Landlord&apos;s condition:</strong> {home.eligibility}
        </p>
      )}
      {home.not_stated.length > 0 && (
        <p className="muted">
          <strong>Not stated in the listing:</strong> {home.not_stated.join(", ")}
        </p>
      )}
    </div>
  );
}
