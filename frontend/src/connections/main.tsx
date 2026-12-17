import React from "react";
import ReactDOM from "react-dom/client";
import { ThemeProvider } from "@/contexts/ThemeContext";
import { ConnectionsSignIn } from "./ConnectionsSignIn";
import { StandaloneConnectionsHost } from "./StandaloneConnectionsHost";
import "@fontsource-variable/hanken-grotesk";
import "@fontsource-variable/jetbrains-mono";
import "../index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ThemeProvider>
      <ConnectionsSignIn>
        <StandaloneConnectionsHost />
      </ConnectionsSignIn>
    </ThemeProvider>
  </React.StrictMode>,
);
