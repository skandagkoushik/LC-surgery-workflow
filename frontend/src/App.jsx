import React, { useEffect, useRef, useState } from "react";

const API_BASE = "";

export default function App() {
  const [state, setState] = useState(null);
  const [cases, setCases] = useState([]);
  const [selectedCase, setSelectedCase] = useState("");
  const [speed, setSpeed] = useState(1);
  const [events, setEvents] = useState([]);
  const [evalMetrics, setEvalMetrics] = useState(null);
  const [packs, setPacks] = useState([]);
  const [activePackId, setActivePackId] = useState("laparoscopic_cholecystectomy");
  const [packJsonText, setPackJsonText] = useState("");
  const [showPackEditor, setShowPackEditor] = useState(false);
  const wsRef = useRef(null);

  const fetchMeta = async () => {
    const [cRes, eRes, evRes, pRes] = await Promise.all([
      fetch(`${API_BASE}/api/cases`).then((r) => r.json()),
      fetch(`${API_BASE}/api/events?limit=40`).then((r) => r.json()),
      fetch(`${API_BASE}/api/evaluation`).then((r) => r.json()),
      fetch(`${API_BASE}/api/packs`).then((r) => r.json()),
    ]);
    const loadedCases = cRes.cases || [];
    setCases(loadedCases);
    if (!selectedCase && loadedCases.length > 0) {
      const testCase = loadedCases.find((c) => c.split === "test") || loadedCases[0];
      setSelectedCase(testCase.case_id);
    }
    setEvents(eRes.events || []);
    setEvalMetrics(evRes);
    setPacks(pRes.packs || []);
    setActivePackId(pRes.active_pack_id || "laparoscopic_cholecystectomy");
    if (pRes.active_pack) {
      setPackJsonText(JSON.stringify(pRes.active_pack, null, 2));
    }
  };

  useEffect(() => {
    fetch(`${API_BASE}/api/state`)
      .then((r) => r.json())
      .then(setState);
    fetchMeta();

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/live`);
    wsRef.current = ws;
    ws.onmessage = (msg) => {
      const next = JSON.parse(msg.data);
      if (next?.event === "CHECKLIST_OVERRIDDEN_ACK") {
        fetch(`${API_BASE}/api/events?limit=40`)
          .then((r) => r.json())
          .then((d) => setEvents(d.events || []));
        return;
      }
      if (!next || typeof next !== "object" || !("rules" in next)) {
        return;
      }
      setState(next);
      fetch(`${API_BASE}/api/events?limit=40`)
        .then((r) => r.json())
        .then((d) => setEvents(d.events || []));
    };
    return () => ws.close();
  }, []);

  const startStream = async () => {
    await fetch(`${API_BASE}/api/stream/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_id: selectedCase, speed: Number(speed) }),
    });
  };

  const stopStream = async () => {
    await fetch(`${API_BASE}/api/stream/stop`, { method: "POST" });
  };

  const startLiveCamera = async () => {
    await fetch(`${API_BASE}/api/stream/start_camera`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_index: 0 }),
    });
  };

  const uploadVideo = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/api/stream/upload`, { method: "POST", body: fd });
    const data = await res.json();
    await fetchMeta();
    if (data.case_id) setSelectedCase(data.case_id);
  };

  const toggleCvs = async (criterionId, confirmed) => {
    const res = await fetch(`${API_BASE}/api/action/cvs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ criterion_id: criterionId, confirmed }),
    });
    setState(await res.json());
    fetchMeta();
  };

  const confirmAllCvs = async () => {
    const res = await fetch(`${API_BASE}/api/action/cvs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm_all: true }),
    });
    setState(await res.json());
    fetchMeta();
  };

  const overrideChecklist = async () => {
    const reason = window.prompt(
      "Enter clinical reason for overriding unverified CVS checklist items:",
      "Surgeon clinical judgement override"
    );
    if (reason === null) return;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          event: "CHECKLIST_OVERRIDDEN",
          checklist_type: "cvs",
          reason,
          actor: "surgeon",
        })
      );
      return;
    }
    const res = await fetch(`${API_BASE}/api/action/checklist_override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ checklist_type: "cvs", reason, actor: "surgeon" }),
    });
    const data = await res.json();
    if (data.state) setState(data.state);
    fetchMeta();
  };

  const handleAlert = async (action) => {
    const reason =
      action === "override"
        ? window.prompt("Enter clinical override reason:", "Anatomy verified visually by surgeon")
        : null;
    if (action === "override" && reason === null) return;
    const res = await fetch(`${API_BASE}/api/action/alert`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, reason }),
    });
    setState(await res.json());
    fetchMeta();
  };

  const toggleClosureItem = async (itemId, confirmed) => {
    const res = await fetch(`${API_BASE}/api/action/closure_count`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: itemId, confirmed }),
    });
    setState(await res.json());
    fetchMeta();
  };

  const confirmAllCounts = async () => {
    const res = await fetch(`${API_BASE}/api/action/closure_count`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm_all: true }),
    });
    setState(await res.json());
    fetchMeta();
  };

  const overridePhase = async (phaseId) => {
    const res = await fetch(`${API_BASE}/api/action/phase_override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ phase_id: phaseId || null }),
    });
    setState(await res.json());
    fetchMeta();
  };

  const switchPack = async (packId) => {
    const res = await fetch(`${API_BASE}/api/packs/${packId}/select`, { method: "POST" });
    const data = await res.json();
    setActivePackId(packId);
    setPackJsonText(JSON.stringify(data.pack, null, 2));
    setState(data.state);
  };

  const savePackJson = async () => {
    const parsed = JSON.parse(packJsonText);
    await fetch(`${API_BASE}/api/packs/${activePackId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parsed),
    });
    setShowPackEditor(false);
    fetchMeta();
  };

  if (!state) return <div className="app-shell">Connecting to Alpha Safety Pipeline...</div>;

  const rules = state.rules || {};
  const phases = state.phases_catalog || [];
  const currentPhase = state.current_phase || state.active_phase || {};
  const cbd = state.cbd_tracking || state.cbd_track || {};
  const autoCvs = state.automated_cvs || rules.automated_cvs || {};

  return (
    <div className="app-shell">
      <div className="topbar">
        <div className="brand">
          <h1>Alpha — Phase-Aware Surgical Safety Assistant</h1>
          <small>Team 26NGB20172 · Local Offline Compute · {rules.advisory_notice}</small>
        </div>
        <div className="controls">
          <select value={activePackId} onChange={(e) => switchPack(e.target.value)}>
            {packs.map((p) => (
              <option key={p.pack_id} value={p.pack_id}>
                Pack: {p.name}
              </option>
            ))}
          </select>
          <select value={selectedCase} onChange={(e) => setSelectedCase(e.target.value)}>
            {cases.map((c) => (
              <option key={c.case_id} value={c.case_id}>
                {c.case_id} ({c.dataset} · {c.split})
              </option>
            ))}
          </select>
          <select value={speed} onChange={(e) => setSpeed(e.target.value)}>
            <option value={1}>Native FPS (24-60 FPS)</option>
            <option value={0}>Max FPS (Uncapped)</option>
            <option value={2}>2x Speed</option>
            <option value={5}>5x Speed</option>
          </select>
          {!state.running ? (
            <>
              <button className="primary" onClick={startStream}>
                Start Case
              </button>
              <button onClick={startLiveCamera}>Live Capture (HDMI/Cam)</button>
              <label className="badge" style={{ cursor: "pointer" }}>
                Upload MP4
                <input type="file" accept="video/*" style={{ display: "none" }} onChange={uploadVideo} />
              </label>
            </>
          ) : (
            <button className="danger" onClick={stopStream}>
              Stop
            </button>
          )}
          <button onClick={() => setShowPackEditor(!showPackEditor)}>
            {showPackEditor ? "Close Pack JSON" : "Edit Pack JSON"}
          </button>
        </div>
      </div>

      {/* 7-Phase Surgical Ribbon (Auto-Evaluated) */}
      <div className="phase-ribbon">
        {phases.map((p) => {
          const isActive = currentPhase?.id === p.id;
          const isGate = p.id === "P2" || p.id === "P7";
          const probPct = Math.round((state.phase_probabilities?.[p.id] || 0) * 100);
          return (
            <div
              key={p.id}
              className={`phase-pill ${isActive ? "active" : ""} ${isGate ? "gate" : ""}`}
              onClick={() => overridePhase(isActive && rules.manual_override_active ? null : p.id)}
              title="Auto-identified by TeCNO; click to manually override active phase"
            >
              <div className="pid">
                {p.id} · {probPct}%
              </div>
              <div className="pname">{p.name}</div>
            </div>
          );
        })}
      </div>

      {/* Critical Clipper Safety Alert */}
      {rules.clipper_alert_active && (
        <div className="alert-banner">
          <div>
            <strong>CRITICAL SAFETY ALERT: Clipper detected while CVS is UNCONFIRMED</strong>
            <div>
              Verify all 3 Critical View of Safety criteria before clipping or cutting any duct.
            </div>
          </div>
          <div className="controls">
            <button className="safe" onClick={confirmAllCvs}>
              Confirm CVS Now
            </button>
            <button className="warn" onClick={() => handleAlert("override")}>
              Override
            </button>
            <button onClick={() => handleAlert("dismiss")}>Dismiss</button>
          </div>
        </div>
      )}

      <div className="main-grid">
        <div>
          <div className="card">
            <h2>
              <span>
                Live Laparoscope Feed · Frame {state.frame_idx}/{state.total_frames || "-"}
              </span>
              <span className="badge">
                {rules.manual_override_active ? "MANUAL" : "AUTO"} · {currentPhase?.id}{" "}
                {currentPhase?.name} ({Math.round((state.phase_confidence || 0) * 100)}% conf ·{" "}
                {Math.round(state.phase_elapsed_seconds || 0)}s) · {state.latency_ms} ms
              </span>
            </h2>
            <div className="video-frame">
              {state.running ? (
                <img
                  src={`${API_BASE}/api/stream/mjpeg?case=${encodeURIComponent(state.case_id || "live")}`}
                  alt="Continuous 24 FPS laparoscope stream"
                />
              ) : state.frame_jpeg ? (
                <img src={`data:image/jpeg;base64,${state.frame_jpeg}`} alt="Laparoscope frame" />
              ) : (
                <span style={{ color: "#93a4c3" }}>Select a case and click Start Case</span>
              )}
            </div>
            <div className="badge-row">
              <span className={`badge ${cbd.status === "uncertain" ? "clipper" : "tool"}`}>
                CBD Track: {cbd.status} ({cbd.confidence})
                {cbd.bbox ? ` · bbox [${cbd.bbox.join(", ")}]` : ""}
              </span>
              {cbd.warning && (
                <span className="badge clipper">{cbd.warning}</span>
              )}
              {(state.detected_tools || []).map((t) => (
                <span key={t} className={`badge ${t === "Clipper" ? "clipper" : "tool"}`}>
                  Tool: {t}
                </span>
              ))}
              {rules.manual_override_active && (
                <button className="warn" onClick={() => overridePhase(null)}>
                  Clear Manual Phase Override
                </button>
              )}
            </div>
          </div>

          {evalMetrics?.available && (
            <div className="card">
              <h2>Benchmark & Generalization Metrics</h2>
              <div className="metrics-grid">
                <div className="metric-box">
                  <div className="val">{evalMetrics.cholec80_test_phase_accuracy_pct}%</div>
                  <div className="lbl">Cholec80 Test Phase Acc</div>
                </div>
                <div className="metric-box">
                  <div className="val">{evalMetrics.heichole_external_phase_accuracy_pct}%</div>
                  <div className="lbl">HeiChole External Acc</div>
                </div>
                <div className="metric-box">
                  <div className="val">{evalMetrics.avg_tcn_latency_ms_per_frame} ms</div>
                  <div className="lbl">TCN Latency / Frame</div>
                </div>
              </div>
            </div>
          )}
        </div>

        <div>
          {/* Automated CVS Checklist Gate */}
          <div className="card">
            <h2>
              <span>Critical View of Safety (CVS) Gate · Auto</span>
              <span className="badge">
                {rules.cvs_confirmed
                  ? "CONFIRMED"
                  : rules.show_cvs_checklist
                  ? `ACTIVE (${Math.round((autoCvs.overall_confidence || 0) * 100)}%)`
                  : `STANDBY (${Math.round((autoCvs.overall_confidence || 0) * 100)}%)`}
              </span>
            </h2>
            {(rules.cvs_criteria || []).map((c) => {
              const checked = Boolean(rules.cvs_status?.[c.id]);
              const autoEntry = autoCvs.criteria?.[c.id] || autoCvs[c.id] || {};
              const autoPct = Math.round((autoEntry.confidence || 0) * 100);
              const source = rules.cvs_source?.[c.id] || (checked ? "manual" : "pending");
              return (
                <label key={c.id} className="checklist-item" style={{ justifyContent: "space-between" }}>
                  <span style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(e) => toggleCvs(c.id, e.target.checked)}
                    />
                    <span>{c.label}</span>
                  </span>
                  <span className={`badge ${checked ? "tool" : ""}`}>
                    {source === "auto" ? "AUTO" : source === "manual" ? "MANUAL" : "PENDING"} · {autoPct}%
                  </span>
                </label>
              );
            })}
            {!rules.cvs_confirmed && (
              <div className="controls">
                <button className="safe" onClick={confirmAllCvs}>
                  One-Tap Confirm All 3 CVS Criteria
                </button>
                <button className="warn" onClick={overrideChecklist}>
                  Override Checklist
                </button>
              </div>
            )}
          </div>

          {/* Pre-Closure Count Gate */}
          <div className="card">
            <h2>
              <span>Pre-Closure Count Reminder (P7)</span>
              <span className="badge">
                {rules.closure_counts_confirmed
                  ? "COUNTS COMPLETE"
                  : rules.show_closure_reminder
                  ? "REQUIRED NOW"
                  : "STANDBY"}
              </span>
            </h2>
            {(rules.closure_count_items || []).map((item) => {
              const checked = Boolean(rules.closure_counts?.[item.id]);
              return (
                <label key={item.id} className="checklist-item">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => toggleClosureItem(item.id, e.target.checked)}
                  />
                  <span>{item.label}</span>
                </label>
              );
            })}
            {!rules.closure_counts_confirmed && (
              <button className="primary" onClick={confirmAllCounts}>
                Confirm All Counts
              </button>
            )}
          </div>

          {/* Timestamped Event Log */}
          <div className="card">
            <h2>Timestamped Audit Log (SQLite + JSONL)</h2>
            <div className="event-list">
              {events.map((ev) => (
                <div key={ev.id} className="event-row">
                  <span>
                    <strong>{ev.event_type}</strong> · {ev.phase_id} (f{ev.frame_idx}) · {ev.actor}
                  </span>
                  <span style={{ color: "#93a4c3" }}>
                    {new Date(ev.timestamp).toLocaleTimeString()}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {showPackEditor && (
        <div className="card">
          <h2>
            <span>Hospital Procedure Pack JSON ({activePackId})</span>
            <button className="primary" onClick={savePackJson}>
              Save Pack Changes
            </button>
          </h2>
          <textarea
            rows={14}
            style={{ width: "100%", fontFamily: "monospace" }}
            value={packJsonText}
            onChange={(e) => setPackJsonText(e.target.value)}
          />
        </div>
      )}
    </div>
  );
}
