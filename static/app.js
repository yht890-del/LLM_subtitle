/* =====================================================
   LLM Subtitle Translator — app.js
   전체 JavaScript 로직:
     파일 업로드, LM Studio 설정, 번역 시작,
     SSE 실시간 상태 업데이트, 다운로드
   ===================================================== */

(function () {
  "use strict";

  /* ---------- DOM 요소 캐싱 ---------- */
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const browseBtn = document.getElementById("browse-btn");
  const fileListEl = document.getElementById("file-list");

  const lmUrl = document.getElementById("lm-url");
  const lmPort = document.getElementById("lm-port");
  const lmModel = document.getElementById("lm-model");
  const testConnectionBtn = document.getElementById("test-connection-btn");
  const loadModelsBtn = document.getElementById("load-models-btn");
  const lmStatus = document.getElementById("lm-status");

  const whisperModelSize = document.getElementById("whisper-model-size");
  const whisperDevice = document.getElementById("whisper-device");
  const whisperComputeType = document.getElementById("whisper-compute-type");
  const startTranslateBtn = document.getElementById("start-translate-btn");

  const overallProgress = document.getElementById("overall-progress");
  const overallProgressFill = document.getElementById("overall-progress-fill");
  const overallProgressLabel = document.getElementById("overall-progress-label");

  const statusTbody = document.getElementById("status-tbody");
  const downloadTbody = document.getElementById("download-tbody");
  const downloadAllZipBtn = document.getElementById("download-all-zip-btn");

  /* ---------- 상태 변수 ---------- */
  let uploadedFiles = []; // { file_id, name, size }[]
  let sseSource = null;
  let fileStatusMap = {}; // fileName → { stage, progress, status, message }

  /* ---------- 페이지 로드 시 SSE 연결 ---------- */
  document.addEventListener("DOMContentLoaded", function () {
    connectSSE();
  });

  /* =====================================================
     유틸리티 함수
     ===================================================== */

  /** 파일 크기 가독성 포맷 */
  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  /** LM Studio 전체 URL 조합 */
  function getLmBaseUrl() {
    const url = lmUrl.value.trim().replace(/\/$/, "");
    const port = lmPort.value.trim();
    return `${url}:${port}`;
  }

  /** 상태 메시지 표시 (클래스 기반 색상) */
  function showStatus(el, message, type) {
    el.textContent = message;
    el.className = "status-message";
    if (type) el.classList.add(type);
  }

  /** API 호출 헬퍼 (JSON 응답) */
  async function apiFetch(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      const errBody = await res.text();
      throw new Error(`HTTP ${res.status}: ${errBody}`);
    }
    return res.json();
  }

  /* =====================================================
     1. 파일 업로드 처리
     ===================================================== */

  /** 파일 목록 UI 갱신 */
  function renderFileList() {
    fileListEl.innerHTML = "";
    uploadedFiles.forEach(function (file, index) {
      const li = document.createElement("li");

      const spanName = document.createElement("span");
      spanName.className = "file-name";
      spanName.textContent = file.name + " (" + formatSize(file.size) + ")";

      const btnRemove = document.createElement("button");
      btnRemove.className = "file-remove";
      btnRemove.type = "button";
      btnRemove.textContent = "\u00D7";
      btnRemove.title = "제거";
      btnRemove.addEventListener("click", function () {
        uploadedFiles.splice(index, 1);
        renderFileList();
      });

      li.appendChild(spanName);
      li.appendChild(btnRemove);
      fileListEl.appendChild(li);
    });
  }

  /** 새 파일 추가 (중복 체크 포함) */
  function addFiles(newFiles) {
    for (var i = 0; i < newFiles.length; i++) {
      var f = newFiles[i];
      if (!uploadedFiles.some(function (uf) { return uf.name === f.name; })) {
        uploadedFiles.push({ name: f.name, size: f.size, file_id: null });
      }
    }
    renderFileList();
  }

  /** 파일을 서버에 업로드 */
  async function uploadFilesToServer(files) {
    for (var i = 0; i < files.length; i++) {
      var fd = new FormData();
      fd.append("files", files[i]);
      try {
        var resp = await fetch("/api/upload", { method: "POST", body: fd });
        var data = await resp.json();
        // 백엔드에서 반환한 file_id를 uploadedFiles에 연결
        if (data.uploaded && data.uploaded.length > 0) {
          var uploadedInfo = data.uploaded[0];
          var targetIndex = uploadedFiles.findIndex(function (uf) { return uf.name === files[i].name; });
          if (targetIndex !== -1) {
            uploadedFiles[targetIndex].file_id = uploadedInfo.file_id;
          }
        }
      } catch (e) {
        showStatus(lmStatus, "업로드 실패: " + files[i].name, "error");
      }
    }
  }

  // 드래그 앤 드롭 이벤트 리스너
  dropZone.addEventListener("dragover", function (e) {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", function () {
    dropZone.classList.remove("drag-over");
  });

  dropZone.addEventListener("drop", async function (e) {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    var dropped = e.dataTransfer.files;
    if (dropped.length === 0) return;
    addFiles(dropped);
    await uploadFilesToServer(dropped);
  });

  // 파일 선택 버튼 클릭
  browseBtn.addEventListener("click", function () {
    fileInput.click();
  });

  dropZone.addEventListener("click", function (e) {
    if (e.target !== browseBtn) fileInput.click();
  });

  fileInput.addEventListener("change", async function () {
    var selected = fileInput.files;
    if (selected.length === 0) return;
    addFiles(selected);
    await uploadFilesToServer(selected);
    fileInput.value = ""; // 동일 파일 재선택 가능
  });

  /* =====================================================
     2. LM Studio 설정
     ===================================================== */

  // 연결 테스트 (백엔드 API 경유)
  testConnectionBtn.addEventListener("click", async function () {
    testConnectionBtn.disabled = true;
    try {
      var data = await apiFetch("/api/lm-studio/test", {
        method: "POST",
        body: JSON.stringify({
          base_url: lmUrl.value.trim().replace(/\/$/, ""),
          port: parseInt(lmPort.value.trim()),
        }),
      });
      showStatus(lmStatus, "\u2705 연결 성공!", "success");
    } catch (e) {
      showStatus(lmStatus, "\u274C 연결 실패 — " + e.message, "error");
    } finally {
      testConnectionBtn.disabled = false;
    }
  });

  // 모델 목록 불러오기 (백엔드 API 경유)
  loadModelsBtn.addEventListener("click", async function () {
    loadModelsBtn.disabled = true;
    try {
      var params = new URLSearchParams({
        url: lmUrl.value.trim().replace(/\/$/, ""),
        port: lmPort.value.trim(),
      });
      var data = await apiFetch("/api/lm-studio/models?" + params);
      lmModel.innerHTML = "";
      if (data.data && data.data.length > 0) {
        data.data.forEach(function (m) {
          var opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.id;
          lmModel.appendChild(opt);
        });
        showStatus(lmStatus, "\u2705 모델 " + data.data.length + "개 로드됨", "success");
      } else {
        var noOpt = document.createElement("option");
        noOpt.value = "";
        noOpt.textContent = "— 모델을 찾을 수 없음 —";
        lmModel.appendChild(noOpt);
        showStatus(lmStatus, "\u26A0\uFE0F 로드된 모델이 없습니다", "info");
      }
    } catch (e) {
      showStatus(lmStatus, "\u274C 모델 목록 가져오기 실패 — " + e.message, "error");
    } finally {
      loadModelsBtn.disabled = false;
    }
  });

  /* =====================================================
     3. 번역 시작
     ===================================================== */

  startTranslateBtn.addEventListener("click", async function () {
    if (uploadedFiles.length === 0) {
      alert("먼저 영상을 업로드하세요.");
      return;
    }
    if (!lmModel.value) {
      alert("번역에 사용할 모델을 선택하세요.");
      return;
    }

    startTranslateBtn.disabled = true;
    overallProgress.hidden = false;
    downloadAllZipBtn.hidden = true;

    var payload = {
      file_ids: uploadedFiles.filter(function (f) { return f.file_id; }).map(function (f) { return f.file_id; }),
      lm_studio_base_url: lmUrl.value.trim().replace(/\/$/, ""),
      lm_studio_port: parseInt(lmPort.value.trim()),
      model_name: lmModel.value,
      vision_model: lmModel.value,
      whisper_model_size: whisperModelSize.value,
      whisper_device: whisperDevice.value,
      whisper_compute_type: whisperComputeType.value,
    };

    try {
      // 페이지 로드 시 이미 SSE 연결 수립됨 — 기존 연결 유지
      if (!sseSource) {
        connectSSE();
      }
      await apiFetch("/api/translate/start", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      showStatus(lmStatus, "\u2705 번역 작업 시작됨", "success");
    } catch (e) {
      showStatus(lmStatus, "\u274C 번역 시작 실패 — " + e.message, "error");
      startTranslateBtn.disabled = false;
    }
  });

  /* =====================================================
     4. SSE 실시간 상태 업데이트
     ===================================================== */

  var sseReconnectAttempts = 0;
  var sseMaxReconnectAttempts = 5;

  function connectSSE() {
    if (sseSource) sseSource.close();

    console.log("[SSE] 연결 시도...");
    sseSource = new EventSource("/api/sse/events");

    sseSource.onopen = function () {
      console.log("[SSE] 연결 성공!");
      sseReconnectAttempts = 0;
    };

    sseSource.addEventListener("file_status", function (e) {
      var data = JSON.parse(e.data);
      // heartbeat는 콘솔에 간단히 기록
      if (data.type === "heartbeat") {
        console.log("[SSE] 하트비트 수신");
        return;
      }
      // 백엔드가 file_id 필드로 발송하므로 프론트엔드도 file_id로 읽음
      if (!data.file_id) return;
      console.log("[SSE] 파일 상태 업데이트:", data.filename, "-", data.stage,
                  data.progress + "%");
      fileStatusMap[data.file_id] = data;
      updateFileRow(data);
      updateOverallProgress();
    });

    sseSource.addEventListener("completed", function () {
      console.log("[SSE] 전체 번역 완료 이벤트 수신");
      showStatus(lmStatus, "\u2705 전체 번역 완료!", "success");
      startTranslateBtn.disabled = false;
      downloadAllZipBtn.hidden = false;
      if (sseSource) sseSource.close();
    });

    sseSource.addEventListener("error_msg", function (e) {
      console.warn("[SSE] 오류 메시지:", e.data);
      showStatus(lmStatus, "\u26A0\uFE0F " + e.data, "warning");
    });

    sseSource.onerror = function () {
      console.error("[SSE] 연결 오류 발생. 재연결 시도:", sseReconnectAttempts + 1);
      sseReconnectAttempts++;

      if (sseReconnectAttempts >= sseMaxReconnectAttempts) {
        console.error("[SSE] 최대 재연결 횟수 초과, 연결 종료");
        showStatus(lmStatus, "\u274C SSE 연결 오류 — 재시도 실패", "error");
        sseSource.close();
      } else {
        // EventSource는 자동으로 재연결 시도하지만,
        // 최대 횟수 초과 시 명시적으로 종료
        showStatus(lmStatus, "\u26A0\uFE0F SSE 연결 끊김 — 재연결 중...", "warning");
      }
    };
  }

  /** 파일별 진행 행 업데이트 (또는 생성) */
  function updateFileRow(data) {
    var fileId = data.file_id || "";
    var safeId = fileId.replace(/[^a-zA-Z0-9]/g, "_");
    var rowId = "row-" + safeId;
    var row = document.getElementById(rowId);

    if (!row) {
      row = document.createElement("tr");
      row.id = rowId;
      // file_id가 UUID이므로 파일명(filename)을 표시
      var displayName = data.filename || fileId;
      row.innerHTML =
        '<td class="file-name">' + displayName + '</td>' +
        '<td id="stage-' + rowId + '"></td>' +
        '<td><div class="mini-progress"><div class="mini-progress-fill" id="fill-' + rowId + '"></div></div></td>' +
        '<td id="status-' + rowId + '"></td>' +
        '<td id="msg-' + rowId + '"></td>';
      statusTbody.appendChild(row);
    }

    // 단계 표시 — 한국어로 변환
    var stageEl = document.getElementById("stage-" + rowId);
    if (stageEl) {
      var stageNames = {
        "detecting": "자막 감지",
        "removing": "번입 제거",
        "transcribing": "음성 인식",
        "translating": "번역 중",
        "burning": "자막 번입",
        "done": "완료",
        "error": "오류",
        "pending": "대기",
      };
      stageEl.textContent = stageNames[data.stage] || data.stage || "";
    }

    // 진행률 바
    var fillEl = document.getElementById("fill-" + rowId);
    if (fillEl) {
      var pct = Math.round(data.progress || 0);
      fillEl.style.width = pct + "%";
      // 상태별 색상 — 오류/완료는 우선 적용
      if (data.status === "error") {
        fillEl.style.background = "var(--color-danger)";
      } else if (data.status === "done") {
        fillEl.style.background = "var(--color-success)";
      } else {
        // 단계별 색상 구분
        var stageColors = {
          "detecting": "#f59e0b",
          "removing": "#ec4899",
          "transcribing": "#3b82f6",
          "translating": "#8b5cf6",
          "burning": "#10b981",
        };
        fillEl.style.background = stageColors[data.stage] || "var(--color-primary)";
      }
    }

    // 상태 배지
    var statusEl = document.getElementById("status-" + rowId);
    if (statusEl) {
      var badgeClass = "badge--idle";
      var icon = "\u26AA";
      if (data.status === "running") { badgeClass = "badge--running"; icon = "\u23F3"; }
      else if (data.status === "done") { badgeClass = "badge--done"; icon = "\u2705"; }
      else if (data.status === "error") { badgeClass = "badge--error"; icon = "\u274C"; }
      statusEl.innerHTML = '<span class="badge ' + badgeClass + '">' + icon + " " + (data.status || "대기") + "</span>";
    }

    // 메시지
    var msgEl = document.getElementById("msg-" + rowId);
    if (msgEl) msgEl.textContent = data.message || "";

    // 완료 시 다운로드 행 추가
    if (data.status === "done") {
      var displayName = data.filename || fileId;
      addDownloadRow(displayName, data.output_video_url, data.output_srt_url);
    }
  }

  /** 전체 진행률 계산 */
  function updateOverallProgress() {
    var keys = Object.keys(fileStatusMap);
    if (keys.length === 0) return;
    var total = 0;
    keys.forEach(function (k) {
      total += fileStatusMap[k].progress || 0;
    });
    var avg = Math.round(total / keys.length);
    overallProgressFill.style.width = avg + "%";
    overallProgressLabel.textContent = avg + "%";
  }

  /* =====================================================
     5. 다운로드
     ===================================================== */

  /** 완료된 파일에 대해 다운로드 행 추가 (중복 방지) */
  function addDownloadRow(fileName, videoUrl, srtUrl) {
    var existing = document.getElementById("dl-" + fileName.replace(/[^a-zA-Z0-9]/g, "_"));
    if (existing) return;

    var row = document.createElement("tr");
    row.id = "dl-" + fileName.replace(/[^a-zA-Z0-9]/g, "_");

    var tdName = document.createElement("td");
    tdName.textContent = fileName;

    var tdVideo = document.createElement("td");
    if (videoUrl) {
      var aVideo = document.createElement("a");
      aVideo.className = "download-link";
      aVideo.href = videoUrl;
      aVideo.download = "";
      aVideo.textContent = "\u25B6\uFE0F 영상 다운로드";
      tdVideo.appendChild(aVideo);
    }

    var tdSrt = document.createElement("td");
    if (srtUrl) {
      var aSrt = document.createElement("a");
      aSrt.className = "download-link";
      aSrt.href = srtUrl;
      aSrt.download = "";
      aSrt.textContent = "\u2630 자막 다운로드";
      tdSrt.appendChild(aSrt);
    }

    row.appendChild(tdName);
    row.appendChild(tdVideo);
    row.appendChild(tdSrt);
    downloadTbody.appendChild(row);
  }

  // 전체 ZIP 다운로드
  downloadAllZipBtn.addEventListener("click", function () {
    window.location.href = "/api/download/all-zip";
  });

})();
