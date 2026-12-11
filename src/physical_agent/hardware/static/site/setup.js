const readme = document.querySelector("#agent-readme");
const copyButton = document.querySelector("#copy-agent");
const copyControls = document.querySelector(".setup-copy-controls");
const status = document.querySelector("#copy-status");

copyControls.hidden = false;
copyButton.addEventListener("click", async () => {
  status.textContent = "";
  try {
    await navigator.clipboard.writeText(readme.value.trim());
    status.textContent = "Copied to clipboard.";
  } catch {
    readme.focus();
    readme.select();
    status.textContent = "README selected. Press Ctrl+C or Cmd+C to copy.";
  }
});
