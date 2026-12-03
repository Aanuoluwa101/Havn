import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Havn",
  description: "Find a place to rent in Abuja, with the honest downsides.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
