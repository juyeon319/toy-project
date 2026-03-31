/* ═══════════════════════════════════════════════
   DocuMind AI — app.js
   PDF 업로드 SSE + 채팅 SSE 스트리밍
═══════════════════════════════════════════════ */

(function () {
  'use strict';

  // ── DOM refs ────────────────────────────────
  const sidebar      = document.getElementById('sidebar');
  const sidebarToggle= document.getElementById('sidebarToggle');
  const mobileMenuBtn= document.getElementById('mobileMenuBtn');
  const uploadBox    = document.getElementById('uploadBox');
  const uploadBtn    = document.getElementById('uploadBtn');
  const fileInput    = document.getElementById('fileInput');
  const progressPanel= document.getElementById('progressPanel');
  const progressBar  = document.getElementById('progressBar');
  const progressText = document.getElementById('progressText');
  const docInfo      = document.getElementById('docInfo');
  const docName      = document.getElementById('docName');
  const docChunks    = document.getElementById('docChunks');
  const chatArea     = document.getElementById('chatArea');
  const emptyState   = document.getElementById('emptyState');
  const messages     = document.getElementById('messages');
  const queryInput   = document.getElementById('queryInput');
  const sendBtn      = document.getElementById('sendBtn');
  const resetChatBtn = document.getElementById('resetChatBtn');
  const resetDbBtn   = document.getElementById('resetDbBtn');
  const reuploadBtn  = document.getElementById('reuploadBtn');
  const topKSelect   = document.getElementById('topK');
  const toast        = document.getElementById('toast');
  const headerTitle  = document.getElementById('headerTitle');
  const chips        = document.querySelectorAll('.chip');

  let isStreaming = false;
  let isReady = false;

  // ── Init ─────────────────────────────────────
  async function init() {
    try {
      const res = await fetch('/api/status');
      const data = await res.json();
      if (data.ready) {
        setReady(data.pdf_name, data.chunk_count);
        
        // 기존 대화 복원
        if (data.messages && data.messages.length > 0) {
          data.messages.forEach(msg => {
            if (msg.role !== 'system') {
              appendMessage(msg.role, msg.content);
            }
          });
        }
      }
    } catch (e) { /* 서버 오프라인 */ }
  }

  function setReady(name, chunks) {
    isReady = true;
    docName.textContent    = name || '문서 로드됨';
    docChunks.textContent  = `${chunks || '?'} 청크`;
    docInfo.hidden         = false;
    uploadBox.hidden       = true;
    queryInput.disabled    = false;
    sendBtn.disabled       = false;
    headerTitle.textContent = name ? `📄 ${name}` : 'PDF 문서 분석 AI';
  }

  // ── Toast ────────────────────────────────────
  let toastTimer;
  function showToast(msg, type = '') {
    toast.textContent = msg;
    toast.className = `toast show ${type}`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toast.className = 'toast'; }, 3000);
  }

  // ── Sidebar toggle ───────────────────────────
  sidebarToggle.addEventListener('click', () => {
    sidebar.classList.toggle('collapsed');
  });
  mobileMenuBtn.addEventListener('click', () => {
    sidebar.classList.toggle('open');
  });
  // 모바일: 사이드바 밖 클릭 시 닫기
  document.addEventListener('click', (e) => {
    if (window.innerWidth <= 768 && sidebar.classList.contains('open')) {
      if (!sidebar.contains(e.target) && e.target !== mobileMenuBtn) {
        sidebar.classList.remove('open');
      }
    }
  });

  // ── Drag & Drop ──────────────────────────────
  uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
  });
  uploadBox.addEventListener('dragleave', () => uploadBox.classList.remove('dragover'));
  uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });
  uploadBox.addEventListener('click', (e) => {
    if (e.target === uploadBox || e.target.classList.contains('upload-icon') || e.target.classList.contains('upload-hint')) {
      fileInput.click();
    }
  });
  uploadBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  // ── PDF Upload (SSE) ─────────────────────────
  const STEP_PROGRESS = { hash: 10, parse: 30, chunk: 55, embed: 80, db: 95, done: 100 };

  async function handleFile(file) {
    if (!file.name.endsWith('.pdf')) { showToast('❌ PDF 파일만 업로드할 수 있습니다.', 'error'); return; }

    // UI 초기화
    uploadBox.hidden    = false;
    docInfo.hidden      = true;
    progressPanel.hidden = false;
    progressBar.style.width = '5%';
    progressText.textContent = '업로드 중...';
    queryInput.disabled = true;
    sendBtn.disabled    = true;
    isReady = false;

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('/api/upload', { method: 'POST', body: formData });
      const reader   = response.body.getReader();
      const decoder  = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          try {
            const ev = JSON.parse(line.slice(6));
            const pct = STEP_PROGRESS[ev.step] || 0;
            progressBar.style.width = pct + '%';
            progressText.textContent = ev.msg;

            if (ev.step === 'done') {
              setTimeout(() => {
                progressPanel.hidden = true;
                uploadBox.hidden = true;
                setReady(ev.filename, ev.chunks);
                showToast(`✅ ${ev.filename} 처리 완료 (${ev.chunks}청크)`, 'success');
                clearMessages();
              }, 500);
            } else if (ev.step === 'error') {
              progressPanel.hidden = true;
              showToast('❌ 오류: ' + ev.msg, 'error');
            }
          } catch (_) {}
        }
      }
    } catch (e) {
      progressPanel.hidden = true;
      showToast('❌ 서버 연결 오류', 'error');
    }
  }

  // ── Chat ─────────────────────────────────────
  function clearMessages() {
    messages.innerHTML = '';
    emptyState.style.display = 'flex';
  }

  function hideEmpty() {
    emptyState.style.display = 'none';
  }

  function appendMessage(role, content = '') {
    hideEmpty();
    const div = document.createElement('div');
    div.className = `msg ${role}`;

    const avatarText = role === 'user' ? '🙋' : '🤖';
    const nameText   = role === 'user' ? 'You' : 'DocuMind AI';

    div.innerHTML = `
      <div class="msg-avatar">${avatarText}</div>
      <div class="msg-body">
        <div class="msg-name">${nameText}</div>
        <div class="msg-text"></div>
      </div>
    `;
    messages.appendChild(div);
    const textEl = div.querySelector('.msg-text');
    if (content) textEl.textContent = content;
    scrollBottom();
    return textEl;
  }

  function scrollBottom() {
    chatArea.scrollTop = chatArea.scrollHeight;
  }

  let stopRequested = false;
  const stopBtn = document.getElementById('stopBtn');

  stopBtn.addEventListener('click', async () => {
    if (!isStreaming) return;
    try {
      await fetch('/api/stop', { method: 'POST' });
      stopRequested = true;
      stopBtn.hidden = true;
      sendBtn.hidden = false;
      showToast('⚠️ 답변 생성을 중지했습니다.', '');
    } catch (e) {
      console.error(e);
    }
  });

  async function sendQuery(query) {
    if (!query.trim() || isStreaming || !isReady) return;

    isStreaming = true;
    stopRequested = false;
    queryInput.disabled = true;
    sendBtn.hidden = true;
    stopBtn.hidden = false;

    appendMessage('user', query);
    const aiTextEl = appendMessage('assistant');

    // 타이핑 인디케이터
    const dots = document.createElement('div');
    dots.className = 'thinking-dots';
    dots.innerHTML = '<span></span><span></span><span></span>';
    aiTextEl.appendChild(dots);
    scrollBottom();

    try {
      const topK = parseInt(topKSelect.value, 10);
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: topK }),
      });

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let full = '';
      let started = false;

      // 커서 추가
      const cursor = document.createElement('span');
      cursor.className = 'cursor';

      while (!stopRequested) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();

        for (const line of lines) {
          if (stopRequested) break;
          if (!line.startsWith('data: ')) continue;
          try {
            const ev = JSON.parse(line.slice(6));
            if (ev.chunk !== undefined) {
              if (!started) {
                dots.remove();
                aiTextEl.textContent = '';
                aiTextEl.appendChild(cursor);
                started = true;
              }
              // 이스케이프 처리된 개행 복원
              const text = ev.chunk.replace(/\\n/g, '\n');
              full += text;
              // cursor 앞에 텍스트 삽입
              cursor.insertAdjacentText('beforebegin', text);
              scrollBottom();
            } else if (ev.done) {
              cursor.remove();
            } else if (ev.error) {
              dots.remove();
              aiTextEl.textContent = '⚠️ 오류: ' + ev.error;
            }
          } catch (_) {}
        }
      }
      
      if (stopRequested) {
        cursor.remove();
      }

    } catch (e) {
      dots.remove();
      aiTextEl.textContent = '⚠️ 서버 연결 오류가 발생했습니다.';
    } finally {
      isStreaming = false;
      queryInput.disabled = false;
      sendBtn.hidden = false;
      stopBtn.hidden = true;
      queryInput.focus();
      scrollBottom();
    }
  }

  // ── Input events ─────────────────────────────
  sendBtn.addEventListener('click', () => {
    const q = queryInput.value.trim();
    if (q) { queryInput.value = ''; autoResize(); sendQuery(q); }
  });

  queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      const q = queryInput.value.trim();
      if (q) { queryInput.value = ''; autoResize(); sendQuery(q); }
    }
  });

  queryInput.addEventListener('input', autoResize);

  function autoResize() {
    queryInput.style.height = 'auto';
    queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + 'px';
  }

  // ── Example chips ────────────────────────────
  chips.forEach(chip => {
    chip.addEventListener('click', () => {
      if (!isReady) { showToast('먼저 PDF를 업로드해주세요 📄', ''); return; }
      sendQuery(chip.dataset.q);
    });
  });

  // ── Reset buttons ────────────────────────────
  resetChatBtn.addEventListener('click', async () => {
    try {
      await fetch('/api/reset', { method: 'POST' });
      clearMessages();
      showToast('🔄 대화가 초기화되었습니다.', 'success');
    } catch { showToast('❌ 초기화 실패', 'error'); }
  });

  resetDbBtn.addEventListener('click', async () => {
    if (!confirm('DB를 초기화하면 업로드한 PDF 데이터가 삭제됩니다. 계속하시겠습니까?')) return;
    try {
      await fetch('/api/reset-db', { method: 'POST' });
      isReady = false;
      uploadBox.hidden = false;
      docInfo.hidden = true;
      queryInput.disabled = true;
      sendBtn.disabled = true;
      clearMessages();
      headerTitle.textContent = 'PDF 문서 분석 AI';
      showToast('🗑️ DB가 초기화되었습니다.', '');
    } catch { showToast('❌ 초기화 실패', 'error'); }
  });

  reuploadBtn.addEventListener('click', () => {
    docInfo.hidden   = true;
    uploadBox.hidden = false;
    fileInput.click();
  });

  // ── Start ────────────────────────────────────
  init();
})();
