// Loaded before the page is drawn, so a chosen look never flashes in the other one first.
try {
  const look = localStorage.getItem("navagent.look");
  if (look === "light" || look === "dark") document.documentElement.dataset.theme = look;
} catch { /* storage is off: follow the system */ }
