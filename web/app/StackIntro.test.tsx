import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { StackIntro } from "./StackIntro";

describe("StackIntro", () => {
  it("says what a visitor gets, that the text stays local, which languages work, and where the source is", () => {
    render(<StackIntro />);

    expect(screen.getByRole("heading", { level: 1, name: "See what is in a text" })).toBeTruthy();
    expect(screen.getByText(/people, places and organisations/)).toBeTruthy();
    expect(screen.getByText(/stays on this device.*English, German and Spanish/)).toBeTruthy();
    expect(screen.getByRole("link", { name: "Source code on GitHub" }).getAttribute("href")).toBe(
      "https://github.com/moritzbrantner/nlp-stack",
    );
  });
});
