import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "BreachSignal | HIPAA Mega-Breach Risk",
  description:
    "Estimate HIPAA mega-breach risk from structured incident characteristics and review model explanations.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
