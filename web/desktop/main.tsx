import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./desktop.css";
import DesktopApp from "./DesktopApp";

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <DesktopApp />
    </StrictMode>,
  );
}
