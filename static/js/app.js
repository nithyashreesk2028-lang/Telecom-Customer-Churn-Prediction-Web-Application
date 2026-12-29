document.querySelectorAll("form").forEach((form) => {
  form.addEventListener("submit", () => {
    const button = form.querySelector("button[type='submit']");
    if (button) {
      button.textContent = "Analyzing...";
      button.disabled = true;
    }
  });
});

const themeToggle = document.querySelector("#theme-toggle");

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.dataset.theme = isDark ? "dark" : "light";
  themeToggle.textContent = isDark ? "Light mode" : "Dark mode";
  themeToggle.setAttribute("aria-pressed", String(isDark));
  localStorage.setItem("telecom-churn-theme", isDark ? "dark" : "light");

  if (window.Plotly) {
    const textColor = isDark ? "#e4eaf2" : "#172033";
    const gridColor = isDark ? "#293548" : "#e8edf4";
    document.querySelectorAll(".js-plotly-plot").forEach((chart) => {
      Plotly.relayout(chart, {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        "font.color": textColor,
        "legend.font.color": textColor,
        "xaxis.gridcolor": gridColor,
        "yaxis.gridcolor": gridColor,
        "xaxis.zerolinecolor": gridColor,
        "yaxis.zerolinecolor": gridColor,
      });
    });
  }
}

if (themeToggle) {
  const initialTheme = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  applyTheme(initialTheme);
  themeToggle.addEventListener("click", () => {
    const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(nextTheme);
  });
}
