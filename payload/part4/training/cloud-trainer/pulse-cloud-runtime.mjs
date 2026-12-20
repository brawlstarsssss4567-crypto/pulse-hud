const isSecure = typeof location !== "undefined" && location.protocol === "https:";
if (isSecure && "serviceWorker" in navigator) {
  navigator.serviceWorker.register("./pulse-cloud-sw.js", {
    scope: "./",
    updateViaCache: "none"
  }).then(registration => {
    registration.update().catch(() => {});
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") registration.update().catch(() => {});
    });
    window.dispatchEvent(new CustomEvent("pulse:runtime-ready", {
      detail: { serviceWorker: "registered", cache: "app-shell" }
    }));
  }).catch(error => {
    console.warn("PULSE offline shell registration failed:", error && error.message ? error.message : error);
    window.dispatchEvent(new CustomEvent("pulse:runtime-ready", {
      detail: { serviceWorker: "unavailable" }
    }));
  });
}
