import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";

const title = "See what is in a text | NLP Stack";
const description =
  "Paste a text or open a file and get a summary, its key terms, the people, places and organisations it mentions, and its topics. Your text stays on your device.";

export const metadata: Metadata = {
  metadataBase: new URL("https://moritzbrantner.github.io"),
  title,
  description,
  alternates: { canonical: "/nlp-stack/" },
  openGraph: { type: "website", siteName: "NLP Stack", url: "/nlp-stack/", title, description },
  twitter: { card: "summary_large_image", title, description },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
