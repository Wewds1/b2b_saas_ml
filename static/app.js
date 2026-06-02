const form = document.getElementById("predict-form");
const results = document.getElementById("results");

function toPayload(formData) {
  const payload = Object.fromEntries(formData.entries());
  for (const [key, value] of Object.entries(payload)) {
    if (value.trim() !== "" && !Number.isNaN(Number(value)) && ![
      "country",
      "region",
      "industry",
      "company_size_band",
      "customer_segment",
      "contract_type",
      "plan_tier",
      "pricing_model",
      "support_tier",
      "acquisition_channel",
    ].includes(key)) {
      payload[key] = Number(value);
    }
  }
  return payload;
}

function renderResult(payload) {
  results.hidden = false;
  results.innerHTML = `
    <div class="metrics">
      <div class="metric">
        <div class="label">Churn probability</div>
        <div class="value">${(payload.churn_probability * 100).toFixed(1)}%</div>
      </div>
      <div class="metric">
        <div class="label">Risk band</div>
        <div class="value">${payload.risk_band}</div>
      </div>
      <div class="metric">
        <div class="label">Recommended action</div>
        <div class="value">${payload.recommended_action}</div>
      </div>
      <div class="metric">
        <div class="label">Model source</div>
        <div class="value">${payload.model_source}</div>
      </div>
    </div>
    <p class="note">The interface is intentionally plain so the model story stays easy to read.</p>
  `;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = toPayload(new FormData(form));
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
  renderResult(await response.json());
});

