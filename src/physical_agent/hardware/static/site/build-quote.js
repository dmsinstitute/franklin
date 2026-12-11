const quoteForm = document.getElementById("build-quote");
const quoteStatus = document.getElementById("quote-status");
const prefill = new URLSearchParams(location.search);
const service = quoteForm.elements.namedItem("service");
if ([...service.options].some(({value}) => value === prefill.get("service"))) {
  service.value = prefill.get("service");
}
const quantity = quoteForm.elements.namedItem("quantity");
const destination = quoteForm.elements.namedItem("destination");
const destinationLabel = destination.parentElement;
function updateServiceFields() {
  const review = service.value === "AI-assisted design review";
  quantity.disabled = review;
  quantity.parentElement.hidden = review;
  destination.disabled = review;
  destinationLabel.hidden = review;
  destination.required = !review;
}
service.addEventListener("change", updateServiceFields);
updateServiceFields();
for (const name of ["design", "details"]) {
  const field = quoteForm.elements.namedItem(name);
  field.value = (prefill.get(name) ?? "").slice(0, field.maxLength);
}
quoteForm.querySelector("button[type=submit]").disabled = false;

quoteForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = new FormData(quoteForm);
  const design = fields.get("design").trim();
  const destination = fields.get("destination")?.trim();
  const review = fields.get("service") === "AI-assisted design review";
  if (!design || (!review && !destination)) {
    quoteStatus.textContent = "Enter the design and shipping destination.";
    return;
  }

  const subject = encodeURIComponent("PhysIDE build quote");
  const body = encodeURIComponent([
    "Please quote the following build:",
    "",
    "Service: " + fields.get("service"),
    "Design: " + design,
    ...(!review ? ["Quantity: " + fields.get("quantity"),
      "Shipping country and postal code: " + destination] : []),
    "Details: " + (fields.get("details").trim() || "None"),
  ].join("\r\n"));

  quoteStatus.textContent = "If an email draft doesn’t open, use the direct email link below.";
  window.location.href = "mailto:david@dmsinstitute.org?subject=" + subject + "&body=" + body;
});
