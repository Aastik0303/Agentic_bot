const h = React.createElement;
const { useEffect, useMemo, useState } = React;

const SESSION_KEY = "neuralnexus-session";

function initialSessionId() {
  const existing = localStorage.getItem(SESSION_KEY);
  if (existing) return existing;
  const next = crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
  localStorage.setItem(SESSION_KEY, next);
  return next;
}

function App() {
  const [sessionId, setSessionId] = useState(initialSessionId);
  const [agents, setAgents] = useState({});
  const [view, setView] = useState("chat");
  const [selectedAgent, setSelectedAgent] = useState("auto");
  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [dataset, setDataset] = useState({ loaded: false });
  const [dataTab, setDataTab] = useState("preview");
  const [plot, setPlot] = useState({ plot_type: "Histogram", x_col: "", y_col: "", hue_col: "" });
  const [plotImage, setPlotImage] = useState("");
  const [dataInput, setDataInput] = useState("");
  const [dataMessages, setDataMessages] = useState([]);

  async function api(path, options = {}) {
    const headers = { "X-Session-Id": sessionId, ...(options.headers || {}) };
    const response = await fetch(path, { ...options, headers });
    const nextSession = response.headers.get("X-Session-Id");
    if (nextSession && nextSession !== sessionId) {
      setSessionId(nextSession);
      localStorage.setItem(SESSION_KEY, nextSession);
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "Request failed.");
    return data;
  }

  useEffect(() => {
    api("/api/agents")
      .then((data) => setAgents(data.agents || {}))
      .catch((err) => setError(err.message));
  }, []);

  const agentOptions = useMemo(() => Object.keys(agents), [agents]);
  const columns = dataset.columns || [];
  const numericColumns = dataset.num_cols || [];
  const catColumns = dataset.cat_cols || [];

  async function sendChat(event) {
    event.preventDefault();
    const text = chatInput.trim();
    if (!text || busy) return;
    setBusy(true);
    setError("");
    setChatInput("");
    setMessages((current) => [...current, { role: "user", content: text }]);
    try {
      const data = await api("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, agent: selectedAgent }),
      });
      setMessages((current) => [...current, data.message]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function resetChat() {
    setMessages([]);
    setError("");
    await api("/api/chat/reset", { method: "POST" }).catch((err) => setError(err.message));
  }

  async function uploadDocument(event) {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    setStatus("Indexing document...");
    setError("");
    try {
      const data = await api("/api/documents", { method: "POST", body: form });
      setStatus(data.message);
    } catch (err) {
      setError(err.message);
      setStatus("");
    }
  }

  async function loadYoutube() {
    if (!youtubeUrl.trim()) return;
    setStatus("Loading transcript...");
    setError("");
    try {
      const data = await api("/api/youtube", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: youtubeUrl.trim() }),
      });
      setStatus(data.message);
    } catch (err) {
      setError(err.message);
      setStatus("");
    }
  }

  async function uploadDataset(event) {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    setStatus("Parsing dataset...");
    setError("");
    try {
      const data = await api("/api/data/upload", { method: "POST", body: form });
      setDataset(data);
      setDataTab("preview");
      setPlotImage("");
      setDataMessages([]);
      setStatus(`${file.name}: ${data.shape[0]} rows x ${data.shape[1]} columns`);
    } catch (err) {
      setError(err.message);
      setStatus("");
    }
  }

  async function generatePlot(event) {
    event.preventDefault();
    setError("");
    setStatus("Rendering plot...");
    try {
      const data = await api("/api/data/plot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(emptyToNull(plot)),
      });
      setPlotImage(data.image);
      setStatus("");
    } catch (err) {
      setError(err.message);
      setStatus("");
    }
  }

  async function askData(event) {
    event.preventDefault();
    const text = dataInput.trim();
    if (!text || busy) return;
    setBusy(true);
    setError("");
    setDataInput("");
    setDataMessages((current) => [...current, { role: "user", type: "text", content: text }]);
    try {
      const data = await api("/api/data/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      setDataMessages((current) => [...current, ...(data.messages || [])]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return h("div", { className: "shell" },
    h("aside", { className: "sidebar" },
      h("div", { className: "brand" },
        h("div", { className: "mark" }, "N"),
        h("div", null,
          h("div", { className: "brand-title" }, "NeuralNexus"),
          h("div", { className: "brand-sub" }, "Multi-agent AI platform")
        )
      ),
      h("div", { className: "section" },
        h("div", { className: "section-title" }, "Agent"),
        h("select", {
          className: "select",
          value: selectedAgent,
          onChange: (event) => setSelectedAgent(event.target.value),
        }, agentOptions.map((key) => h("option", { key, value: key }, agents[key].name))),
        h("div", { className: "agent-desc" }, agents[selectedAgent]?.desc || "")
      ),
      h("div", { className: "section" },
        h("div", { className: "section-title" }, "Document RAG"),
        h("input", { className: "file", type: "file", accept: ".pdf,.txt,.docx", onChange: uploadDocument })
      ),
      h("div", { className: "section" },
        h("div", { className: "section-title" }, "YouTube RAG"),
        h("input", {
          className: "input",
          value: youtubeUrl,
          onChange: (event) => setYoutubeUrl(event.target.value),
          placeholder: "https://youtube.com/watch?v=...",
        }),
        h("button", { className: "button", onClick: loadYoutube }, "Load Video")
      ),
      h("div", { className: "section" },
        h("button", { className: "button danger", onClick: resetChat }, "Clear Chat"),
        h("div", { className: `status ${error ? "error" : ""}` }, error || status)
      )
    ),
    h("main", { className: "main" },
      h("header", { className: "topbar" },
        h("div", { className: "mark" }, "N"),
        h("div", null,
          h("h1", null, "NeuralNexus"),
          h("p", null, "React frontend with FastAPI over the existing LangGraph agent workflow")
        )
      ),
      h("nav", { className: "tabs" },
        h("button", { className: `tab ${view === "chat" ? "active" : ""}`, onClick: () => setView("chat") }, "Multi-Agent Chat"),
        h("button", { className: `tab ${view === "data" ? "active" : ""}`, onClick: () => setView("data") }, "Data Analysis")
      ),
      h("section", { className: "content" },
        view === "chat"
          ? h(ChatView, { agents, messages, chatInput, setChatInput, sendChat, busy })
          : h(DataView, {
              dataset,
              dataTab,
              setDataTab,
              uploadDataset,
              columns,
              numericColumns,
              catColumns,
              plot,
              setPlot,
              generatePlot,
              plotImage,
              dataMessages,
              dataInput,
              setDataInput,
              askData,
              busy,
            })
      )
    )
  );
}

function ChatView({ agents, messages, chatInput, setChatInput, sendChat, busy }) {
  return h(React.Fragment, null,
    h("div", { className: "chat" },
      messages.length === 0 && h("div", { className: "empty" }, "Start a chat or load a document/video from the sidebar."),
      messages.map((message, index) => h(Message, { key: index, message, agents }))
    ),
    h("form", { className: "composer", onSubmit: sendChat },
      h("textarea", {
        className: "textarea",
        value: chatInput,
        onChange: (event) => setChatInput(event.target.value),
        placeholder: "Message NeuralNexus...",
      }),
      h("button", { className: "button", disabled: busy }, busy ? "Thinking..." : "Send")
    )
  );
}

function Message({ message, agents }) {
  const agent = agents[message.agent] || agents.general || {};
  return h("div", { className: `message ${message.role}` },
    h("div", { className: "bubble" },
      message.role === "assistant" && h("div", { className: "agent-label", style: { color: agent.color } }, agent.name || "Assistant"),
      message.content
    )
  );
}

function DataView(props) {
  const dataset = props.dataset;
  return h("div", { className: "grid" },
    h("div", null,
      h("div", { className: "section-title" }, "Dataset"),
      h("input", { className: "file", type: "file", accept: ".csv,.tsv,.xlsx", onChange: props.uploadDataset })
    ),
    !dataset.loaded
      ? h("div", { className: "empty" }, "Upload a CSV, TSV, or XLSX file.")
      : h(React.Fragment, null,
          h("div", { className: "grid stats" },
            stat("Rows", dataset.shape[0]),
            stat("Columns", dataset.shape[1]),
            stat("Numeric", dataset.num_cols.length),
            stat("Missing", Object.values(dataset.nulls).reduce((a, b) => a + b, 0)),
            stat("Duplicates", dataset.duplicates)
          ),
          h("nav", { className: "subtabs" },
            ["preview", "eda", "plot", "chat"].map((tab) =>
              h("button", {
                key: tab,
                className: `subtab ${props.dataTab === tab ? "active" : ""}`,
                onClick: () => props.setDataTab(tab),
              }, tabLabel(tab))
            )
          ),
          props.dataTab === "preview" && h(DataTable, { rows: dataset.preview }),
          props.dataTab === "eda" && h(EdaView, { dataset }),
          props.dataTab === "plot" && h(PlotView, props),
          props.dataTab === "chat" && h(DataChatView, props)
        )
  );
}

function stat(label, value) {
  return h("div", { className: "stat" },
    h("div", { className: "meta" }, label),
    h("div", { className: "stat-value" }, value)
  );
}

function tabLabel(tab) {
  return { preview: "Preview", eda: "EDA", plot: "Visualize", chat: "AI Data Chat" }[tab];
}

function EdaView({ dataset }) {
  const nullRows = Object.entries(dataset.nulls).map(([Column, Nulls]) => ({ Column, Nulls }));
  const dtypeRows = Object.entries(dataset.dtypes).map(([Column, Type]) => ({ Column, Type }));
  return h("div", { className: "grid" },
    h("h3", null, "Null Values"),
    h(DataTable, { rows: nullRows }),
    h("h3", null, "Data Types"),
    h(DataTable, { rows: dtypeRows }),
    dataset.corr && h("div", null,
      h("h3", null, "Correlation Matrix"),
      h(CorrTable, { corr: dataset.corr })
    )
  );
}

function PlotView({ columns, numericColumns, catColumns, plot, setPlot, generatePlot, plotImage }) {
  return h(React.Fragment, null,
    h("form", { className: "plot-controls", onSubmit: generatePlot },
      select("Plot", plot.plot_type, ["Histogram", "Scatter", "Box Plot", "Correlation Heatmap", "Bar Chart", "Line Chart", "Violin", "Pairplot"], (value) => setPlot({ ...plot, plot_type: value })),
      select("X Axis", plot.x_col, ["", ...columns], (value) => setPlot({ ...plot, x_col: value })),
      select("Y Axis", plot.y_col, ["", ...numericColumns], (value) => setPlot({ ...plot, y_col: value })),
      select("Color", plot.hue_col, ["", ...catColumns], (value) => setPlot({ ...plot, hue_col: value })),
      h("button", { className: "button" }, "Generate")
    ),
    plotImage && h("img", { className: "plot-img", src: plotImage, alt: "Generated plot" })
  );
}

function DataChatView({ dataMessages, dataInput, setDataInput, askData, busy }) {
  return h(React.Fragment, null,
    h("div", { className: "chat" },
      dataMessages.length === 0 && h("div", { className: "empty" }, "Ask a question about the loaded dataset."),
      dataMessages.map((message, index) =>
        message.type === "plot"
          ? h("img", { key: index, className: "data-chat-img", src: message.content, alt: "Data chat plot" })
          : h(Message, { key: index, message: { ...message, agent: "document" }, agents: { document: { name: "Data Analyst", color: "#34d399" } } })
      )
    ),
    h("form", { className: "composer", onSubmit: askData },
      h("textarea", {
        className: "textarea",
        value: dataInput,
        onChange: (event) => setDataInput(event.target.value),
        placeholder: "Ask about your data...",
      }),
      h("button", { className: "button", disabled: busy }, busy ? "Analyzing..." : "Ask")
    )
  );
}

function DataTable({ rows }) {
  if (!rows || rows.length === 0) return h("div", { className: "empty" }, "No rows to show.");
  const columns = Object.keys(rows[0]).slice(0, 12);
  return h("div", { className: "table-wrap" },
    h("table", null,
      h("thead", null, h("tr", null, columns.map((col) => h("th", { key: col }, col)))),
      h("tbody", null, rows.map((row, rowIndex) =>
        h("tr", { key: rowIndex }, columns.map((col) => h("td", { key: col }, String(row[col] ?? ""))))
      ))
    )
  );
}

function CorrTable({ corr }) {
  const rows = corr.columns.map((name, rowIndex) => {
    const row = { Column: name };
    corr.columns.forEach((col, colIndex) => {
      const value = corr.values[rowIndex][colIndex];
      row[col] = value === null ? "" : Number(value).toFixed(3);
    });
    return row;
  });
  return h(DataTable, { rows });
}

function select(label, value, options, onChange) {
  return h("label", null,
    h("div", { className: "meta" }, label),
    h("select", { className: "select", value, onChange: (event) => onChange(event.target.value) },
      options.map((option) => h("option", { key: option || "empty", value: option }, option || "Auto"))
    )
  );
}

function emptyToNull(value) {
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, item === "" ? null : item]));
}

ReactDOM.createRoot(document.getElementById("root")).render(h(App));
