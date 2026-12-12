import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Stack Search — Question explorer",
  description: "Find related Stack Overflow questions with MPNet or NumPy TF-IDF.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
