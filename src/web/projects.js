/* AutoLabel 3D — Trang Dự án: Tải dữ liệu lên, theo dõi tiến độ pipeline, mở duyệt 2D/3D, xuất nhãn */
'use strict';

const API = '/api/v1/projects';
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const KIND = { video: 'Video', images: 'Ảnh', nuscenes: 'nuScenes', kitti: 'KITTI', lidar_cam: 'LiDAR + camera' };
const STATUS = { queued: 'Đang chờ', processing: 'Đang xử lý', ready: 'Sẵn sàng', error: 'Lỗi' };
const STEP_STATUS = { pending: 'chờ', running: 'đang chạy', done: 'xong', skipped: 'bỏ qua', error: 'lỗi' };

let picked = [];
let projects = [];
let pollTimer = null;
const openLogs = new Set(); // "<pid>/<step>" đang mở log

// Filter & Sort State
let searchQuery = '';
let sortMode = 'newest';
let filterStatus = 'all';

function toast(msg, error = false) {
  let container = $('toastContainer');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toastContainer';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }

  const el = document.createElement('div');
  el.className = `toast toast-${error ? 'danger' : 'success'}`;
  const icon = error ? 'ri-error-warning-fill' : 'ri-checkbox-circle-fill';
  el.innerHTML = `<i class="${icon}"></i> <span>${esc(msg)}</span>`;
  container.appendChild(el);

  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(-6px)';
    el.style.transition = 'all 0.25s ease';
    setTimeout(() => el.remove(), 250);
  }, error ? 6000 : 3000);
}

async function api(path, opts = {}) {
  // opts.body là object thường -> gửi JSON (FormData giữ nguyên)
  if (opts.body && !(opts.body instanceof FormData)) {
    opts = { ...opts, headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) }, body: JSON.stringify(opts.body) };
  }
  const r = await fetch(API + path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const err = new Error(body?.detail?.message || body?.detail || `HTTP ${r.status}`);
    err.code = body?.detail?.code;
    throw err;
  }
  return body;
}

const fmtSize = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);
const fmtDate = (s) => (s ? new Date(s).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' }) : '');

// ---------- Chọn file tải lên ----------

// File đã chọn: thêm dần được (chọn nhiều lần / kéo thả nhiều lần), hiện thành danh sách, bỏ từng file được.
// Ảnh gộp thành một dự án; mỗi video / tệp nén là một dự án riêng (máy chủ chỉ nhận nhiều file khi tất cả là ảnh).
const IMAGE_RE = /\.(jpe?g|png|bmp)$/i;
const fileKey = (f) => `${f.name}|${f.size}`;
const stem = (name) => name.replace(/\.(tar\.gz|[^.]+)$/i, '').slice(0, 60);

// Tên dự án người dùng gõ cho từng dòng khi tạo nhiều dự án một lúc (khoá = nhóm ảnh hoặc file)
const projNames = new Map();
function groupsOf(files) {
  const images = files.filter((f) => IMAGE_RE.test(f.name));
  const others = files.filter((f) => !IMAGE_RE.test(f.name));
  return [
    ...(images.length ? [{ images: true, files: images, key: '__images__' }] : []),
    ...others.map((f) => ({ images: false, files: [f], key: fileKey(f) })),
  ];
}
const projName = (g) => (projNames.get(g.key) ?? stem(g.files[0].name)).trim() || stem(g.files[0].name);

function renderPicked() {
  const groups = groupsOf(picked);
  const total = picked.reduce((a, f) => a + f.size, 0);
  const list = $('pj-file-list');
  if (list) {
    list.classList.toggle('hidden', !picked.length);
    list.innerHTML = groups.map((g, i) => {
      const size = fmtSize(g.files.reduce((a, f) => a + f.size, 0));
      const name = g.images ? `${g.files.length} ảnh` : g.files[0].name;
      const icon = g.images ? 'ri-image-line' : /\.(mp4|mov|avi|mkv|webm)$/i.test(g.files[0].name) ? 'ri-film-line' : 'ri-file-zip-line';
      // Nhiều dự án: mỗi dòng có ô tên dự án sửa được, tên file hiện nhỏ bên cạnh
      const nameBox = groups.length > 1
        ? `<input class="pj-file-proj" type="text" maxlength="60" data-key="${esc(g.key)}" value="${esc(projNames.get(g.key) ?? stem(g.files[0].name))}" aria-label="Tên dự án cho ${esc(name)}" title="Tên dự án">`
        : '';
      return `<li class="pj-file${nameBox ? ' multi' : ''}"><i class="${icon}"></i>${nameBox}<span class="pj-file-name" title="${esc(g.images ? g.files.slice(0, 20).map((f) => f.name).join(', ') : name)}">${esc(name)}</span>
        <span class="pj-file-size">${size}</span>
        <button type="button" class="pj-file-remove" data-group="${i}" title="Bỏ file" aria-label="Bỏ ${esc(name)}"><i class="ri-close-line"></i></button></li>`;
    }).join('') + (groups.length > 1 ? `<li class="pj-file-note">Sẽ tạo ${groups.length} dự án: mỗi video / tệp nén một dự án${groups[0].images ? ', các ảnh chung một dự án' : ''}. Sửa tên ở đầu mỗi dòng. Tổng ${fmtSize(total)}.</li>` : '');
  }
  const dropEl = $('pj-drop');
  if (dropEl) dropEl.classList.toggle('has-files', picked.length > 0);
  const text = $('pj-drop-text');
  if (text) text.firstChild.textContent = picked.length ? 'Thêm file: kéo thả vào đây hoặc ' : 'Kéo thả file vào đây hoặc ';
  const nameInput = $('pj-name');
  if (nameInput) {
    // Một dự án: đặt tên ở ô "Tên dự án". Nhiều dự án: ô đó ẩn đi, tên từng dự án sửa ngay trong danh sách
    nameInput.closest('.form-item')?.classList.toggle('hidden', groups.length > 1);
    if (groups.length === 1 && !nameInput.value.trim()) nameInput.value = projNames.get(groups[0].key) || stem(picked[0].name);
  }
}

function addPicked(files) {
  const seen = new Set(picked.map(fileKey));
  for (const f of Array.from(files)) if (!seen.has(fileKey(f))) { seen.add(fileKey(f)); picked.push(f); }
  renderPicked();
}

function setPicked(files) {
  picked = [];
  addPicked(files);
}

$('pj-file-list')?.addEventListener('input', (e) => {
  if (e.target.classList.contains('pj-file-proj')) projNames.set(e.target.dataset.key, e.target.value);
});
$('pj-file-list')?.addEventListener('click', (e) => {
  const btn = e.target.closest('.pj-file-remove');
  if (!btn) return;
  const gone = new Set(groupsOf(picked)[Number(btn.dataset.group)].files.map(fileKey));
  picked = picked.filter((f) => !gone.has(fileKey(f)));
  renderPicked();
});

const pickBtn = $('pj-pick');
const filesInput = $('pj-files');
const dropZone = $('pj-drop');

if (pickBtn && filesInput) pickBtn.addEventListener('click', () => filesInput.click());
if (dropZone && filesInput) {
  dropZone.addEventListener('click', (e) => {
    if (e.target === dropZone || e.target.closest('.drop-icon')) filesInput.click();
  });
  dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); filesInput.click(); }
  });
  ['dragenter', 'dragover'].forEach((ev) => dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach((ev) => dropZone.addEventListener(ev, () => dropZone.classList.remove('dragover')));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    if (e.dataTransfer?.files?.length) addPicked(e.dataTransfer.files);
  });
}
if (filesInput) filesInput.addEventListener('change', (e) => { addPicked(e.target.files); e.target.value = ''; });

// ---------- Modal Tạo dự án ----------

function openCreateModal() {
  const modal = $('createProjectModal');
  if (modal) {
    modal.style.display = 'flex';
    const nameInput = $('pj-name');
    if (nameInput) setTimeout(() => nameInput.focus(), 50);
  }
}

function closeCreateModal() {
  const modal = $('createProjectModal');
  if (modal) modal.style.display = 'none';
}

const btnOpenCreate = $('btnOpenCreateProject');
if (btnOpenCreate) btnOpenCreate.addEventListener('click', openCreateModal);

const btnEmptyCreate = $('btnEmptyCreate');
if (btnEmptyCreate) btnEmptyCreate.addEventListener('click', openCreateModal);

// projects.html?new=1 (nút "Tải lên dữ liệu" ở trang Tasks & Frames): mở luôn hộp tải lên
if (new URLSearchParams(location.search).has('new')) openCreateModal();

const btnCloseCreate = $('btnCloseCreateProject');
if (btnCloseCreate) btnCloseCreate.addEventListener('click', closeCreateModal);

const btnCancelCreate = $('btnCancelCreateProject');
if (btnCancelCreate) btnCancelCreate.addEventListener('click', closeCreateModal);

const createModal = $('createProjectModal');
if (createModal) {
  createModal.addEventListener('click', (e) => {
    if (e.target === createModal) closeCreateModal();
  });
}

// ---------- Tạo dự án (XHR để theo dõi tiến độ tải lên) ----------

const form = $('pj-form');
if (form) {
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (!picked.length) { toast('Chọn ít nhất một file', true); return; }
    const groups = groupsOf(picked);
    const typedName = $('pj-name')?.value.trim();
    const uploadBox = $('pj-upload');
    const uploadBar = $('pj-upload-bar');
    const uploadText = $('pj-upload-text');
    const submitBtn = $('pj-submit');
    if (uploadBox) uploadBox.classList.remove('hidden');
    if (submitBtn) submitBtn.disabled = true;

    // File lớn (> BIG) tải trước theo từng phần qua /api/v1/uploads: máy chủ web (Railway...) chặn request quá lớn
    const BIG = 32 << 20;
    const sendXhr = (method, url, body, onProgress) => new Promise((resolve) => {
      const xhr = new XMLHttpRequest();
      xhr.open(method, url);
      if (onProgress) xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) onProgress(ev.loaded); };
      xhr.onloadend = () => {
        let json = {};
        try { json = JSON.parse(xhr.responseText); } catch { /* ignore non-json */ }
        resolve({ status: xhr.status, body: json });
      };
      if (body && !(body instanceof FormData) && !(body instanceof Blob)) {
        xhr.setRequestHeader('Content-Type', 'application/json');
        xhr.send(JSON.stringify(body));
      } else xhr.send(body);
    });
    const errOf = (r) => r.body?.detail?.message || r.body?.detail || `HTTP ${r.status || 'mất kết nối'}`;
    const chunkedUpload = async (file, onProgress) => {
      const init = await sendXhr('POST', '/api/v1/uploads', { name: file.name, size: file.size });
      if (init.status !== 200) throw new Error(errOf(init));
      const step = init.body.chunk_size;
      for (let off = 0, i = 0; off < file.size; off += step, i++) {
        let r;
        for (let attempt = 0; attempt < 3; attempt++) { // mạng chập chờn: thử lại phần đó
          r = await sendXhr('PUT', `/api/v1/uploads/${init.body.id}/${i}`, file.slice(off, off + step), (n) => onProgress(off + n));
          if (r.status === 200) break;
        }
        if (r.status !== 200) throw new Error(errOf(r));
      }
      return init.body.id;
    };

    // Tải lần lượt từng dự án (XHR để có tiến độ); dự án lỗi thì giữ file đó lại trong danh sách để thử lại
    const upload = (g, i) => new Promise((resolve) => (async () => {
      const fd = new FormData();
      const total = g.files.reduce((s, f) => s + f.size, 0);
      const tag = groups.length > 1 ? `Dự án ${i + 1}/${groups.length}: ` : '';
      const show = (loaded) => {
        const pct = (100 * loaded) / Math.max(total, 1);
        if (uploadBar) uploadBar.style.width = pct.toFixed(1) + '%';
        if (uploadText) uploadText.textContent = tag + (pct < 100 ? `Đang tải lên ${fmtSize(loaded)} / ${fmtSize(total)}` : 'Đang lưu…');
      };
      let sent = 0;
      try {
        for (const f of g.files.filter((x) => x.size > BIG)) {
          fd.append('upload_ids', await chunkedUpload(f, (n) => show(sent + n)));
          sent += f.size;
        }
      } catch (err) { resolve({ ok: false, error: err.message }); return; }
      g.files.filter((x) => x.size <= BIG).forEach((f) => fd.append('files', f, f.name));
      fd.append('name', (groups.length === 1 && typedName) || projName(g));
      fd.append('kind', 'auto'); // định dạng luôn tự nhận dạng; không giới hạn số frame
      fd.append('tta', $('pj-tta')?.checked ? 'true' : 'false');
      const r = await sendXhr('POST', API, fd, (n) => show(sent + n));
      resolve(r.status === 200 ? { ok: true, name: r.body.name } : { ok: false, error: errOf(r) });
    })());

    (async () => {
      const failed = [];
      const done = [];
      for (let i = 0; i < groups.length; i++) {
        const r = await upload(groups[i], i);
        if (r.ok) done.push(r.name);
        else { failed.push(...groups[i].files); toast(`Không tạo được dự án từ ${groups[i].images ? 'các ảnh' : groups[i].files[0].name}: ${r.error}`, true); }
      }
      if (submitBtn) submitBtn.disabled = false;
      if (uploadBox) uploadBox.classList.add('hidden');
      if (uploadBar) uploadBar.style.width = '0%';
      if (done.length) toast(done.length === 1 ? `Đã tạo dự án “${done[0]}”, đang xử lý` : `Đã tạo ${done.length} dự án, đang xử lý`);
      if (failed.length) { picked = failed; renderPicked(); } else { form.reset(); projNames.clear(); setPicked([]); closeCreateModal(); }
      if (done.length) load();
    })();
  });
}

// ---------- Hiển thị danh sách dự án & Pipeline Steps ----------

// Log thô của bước (output mmdet3d) chỉ để gỡ lỗi: hiện nút khi bước lỗi, hoặc khi mở trang với ?dev=1
const DEV_MODE = new URLSearchParams(location.search).has('dev');

// Lỗi kỹ thuật -> câu người dùng hiểu được; câu gốc vẫn xem được ở "Chi tiết kỹ thuật"
function friendlyError(msg) {
  const m = String(msg || '');
  if (/out of memory|CUDA error: out of memory|OutOfMemory/i.test(m)) return 'Hết bộ nhớ GPU. Đóng bớt ứng dụng dùng GPU rồi bấm Thử lại';
  if (/\.venv-mm3d|môi trường 3D/.test(m)) return 'Chưa cài môi trường 3D, dự án chỉ có nhãn 2D';
  if (/No such file|FileNotFoundError|không thấy/i.test(m)) return 'Thiếu file dữ liệu, kiểm tra lại gói tải lên';
  return m.split('\n')[0].slice(0, 160);
}

function stepHtml(p, s) {
  const pct = s.status === 'done' ? 100 : Math.round(100 * (s.progress || 0));
  let msg = '';
  if (s.status === 'error') msg = friendlyError(s.message);
  else if (s.status === 'done') msg = s.message && (/lệch/.test(s.message) || s.message.startsWith('⚠')) ? s.message : '';
  else msg = s.message || '';
  const warn = msg.startsWith('⚠') || /lệch/.test(msg);
  return `<li class="pipeline-step ${s.status}">
    <div class="step-head">
      <span class="step-dot" aria-hidden="true"></span>
      <span class="step-name">${esc(String(s.label).replace(/\s*\(ensemble\)/, ''))}</span>
      <span class="step-status">${STEP_STATUS[s.status] || s.status}${s.status === 'running' ? ` · ${pct}%` : ''}</span>
    </div>
    ${s.status === 'running' ? `<div class="step-progress-bar"><div class="step-progress-fill" style="width:${pct}%"></div></div>` : ''}
    ${msg ? `<div class="step-msg${warn ? ' warn' : ''}">${esc(msg)}</div>` : ''}
  </li>`;
}

// Bản web (máy GPU riêng): việc đang chờ / phần việc ngoài các bước (tải dữ liệu, làm mờ ảnh, gửi kết quả)
function workerHtml(p) {
  if (p.status === 'queued') return `<div class="pj-worker"><i class="ri-time-line"></i> ${esc(p.message || 'Đang chờ máy xử lý')}</div>`;
  const w = p.worker || {};
  if (p.status !== 'processing' || !w.phase || p.steps.some((s) => s.status === 'running')) return '';
  const pct = Math.round(100 * (w.progress || 0));
  const ago = w.heartbeat_at ? Math.round(Date.now() / 1000 - w.heartbeat_at) : 0;
  const stale = ago > 60 ? ` · mất kết nối máy xử lý ${Math.round(ago / 60)} phút` : '';
  const note = w.labels_ready ? ' · đã duyệt được' : '';
  return `<div class="pj-worker"><span class="spin-dot"></span> ${esc(w.phase)}${pct ? ` · ${pct}%` : ''}${esc(note)}${esc(stale)}
    <div class="step-progress-bar"><div class="step-progress-fill" style="width:${pct}%"></div></div></div>`;
}

function statsHtml(st) {
  const bits = [];
  if (st.frames != null) bits.push(`<b>${st.frames}</b> frame`);
  if (st.scenes != null) bits.push(`<b>${st.scenes}</b> scene`);
  if (st.cameras?.length) bits.push(`<b>${st.cameras.length}</b> camera`);
  if (st.has_lidar) bits.push('<span style="color: #1677ff; font-weight: 500;">✓ Có LiDAR</span>');
  if (st.frames3d != null) bits.push(`<b>${st.frames3d}</b> keyframe 3D`);
  return bits.join(' · ');
}

function cardHtml(p, stepsHtml = p.steps.map((s) => stepHtml(p, s)).join('')) {
  const ready = p.status === 'ready';
  const busy = p.status === 'queued' || p.status === 'processing';
  const u = (mode) => `/ui/?project=${encodeURIComponent(p.id)}&mode=${mode}`;
  const modes = window.projectModes ? projectModes(p) : ['image', 'video'];
  const has2d = ready || p.worker?.labels_ready || (!p.worker?.id && p.steps.some((s) => s.name === 'label2d' && s.status === 'done'));
  // Dự án mẫu (admin bật): ai đăng nhập cũng xem được, chỉ thành viên / admin sửa, chạy lại, xoá
  const mine = !ME || ME.admin || !(p.members || []).length || p.members.some((m) => m.user_id === ME.id);
  // Xoá dự án: chỉ owner / admin (máy chủ cũng chặn)
  const owner = !ME || ME.admin || (p.members || []).some((m) => m.user_id === ME.id && m.role === 'owner');

  return `<article class="project-card-full ${p.status}" data-id="${esc(p.id)}">
    <div class="project-card-header">
      <div>
        <h3>${esc(p.name)}</h3>
        <div class="project-card-meta">
          <span class="kind-tag">${KIND[p.kind] || p.kind || 'Chưa nhận dạng'}</span>
          ${p.public ? `<span class="kind-tag sample-tag" title="Dự án mẫu: mọi tài khoản xem được${mine ? '' : ', không sửa được'}"><i class="ri-star-line"></i> Mẫu</span>` : ''}
          <span>Tạo ngày ${fmtDate(p.created_at)}</span>
          ${statsHtml(p.stats || {}) ? '<span>· ' + statsHtml(p.stats) + '</span>' : ''}
        </div>
      </div>
      <span class="badge ${p.status}">${STATUS[p.status] || p.status}</span>
    </div>

    ${p.message && p.status === 'error' ? `<div class="pj-env" style="margin: 0; padding: 10px 14px;"><i class="ri-error-warning-fill"></i> ${esc(p.message)}</div>` : ''}

    <ol class="pipeline-steps">${stepsHtml}</ol>
    ${workerHtml(p)}

    <div class="card-actions-bar">
      ${modes.includes('3d') ? `<a class="btn-action primary" href="${u('3d')}"><i class="ri-box-3-line"></i> Duyệt 3D</a>` : ''}
      ${modes.filter((m) => m !== '3d').map((m) => `<a class="btn-action primary ${has2d ? '' : 'disabled'}" href="${u(m)}">
        <i class="ri-edit-circle-line"></i> ${m === 'video' ? 'Duyệt video' : modes.includes('3d') ? 'Duyệt 2D' : 'Duyệt ảnh'}</a>`).join('')}

      <a class="btn-action secondary" href="frames.html?project=${encodeURIComponent(p.id)}&name=${encodeURIComponent(p.name)}" title="Danh sách frame">
        <i class="ri-list-check-2"></i> Frame
      </a>


      ${mine ? `<button class="btn-action" data-act="team" title="Thành viên, lời mời, chia việc">
        <i class="ri-team-line"></i> Thành viên${(p.members || []).length ? ` (${p.members.length})` : ''}
      </button>` : ''}

      <span class="card-actions-spacer"></span>

      ${mine && p.status === 'error' ? `<button class="btn-action" data-act="run" title="Chạy lại bước lỗi">
        <i class="ri-restart-line"></i> Thử lại
      </button>` : ''}
      ${owner ? `<button class="btn-action danger" data-act="delete" ${busy ? 'disabled' : ''} title="Chuyển vào Thùng rác, khôi phục được trong 7 ngày">
        <i class="ri-delete-bin-line"></i> Xoá
      </button>` : ''}
    </div>

    ${openTeam.has(p.id) ? teamHtml(p) : ''}

  </article>`;
}

// ---------- nhiều người dùng: thành viên, mời theo link, chia việc ----------
const openTeam = new Set();
const teamCache = {}; // pid -> {members, my_role, assignments, summary, unassigned, invites, lastInvite}
let ME = null;

const ROLE_VI = { owner: 'Chủ dự án', reviewer: 'Người duyệt', annotator: 'Người gán nhãn' };

async function loadTeam(pid) {
  const [m, a] = await Promise.all([api(`/${encodeURIComponent(pid)}/members`), api(`/${encodeURIComponent(pid)}/assignments`)]);
  const t = teamCache[pid] = { ...(teamCache[pid] || {}), ...m, ...a };
  if (t.my_role === 'owner' || ME?.admin) t.invites = await api(`/${encodeURIComponent(pid)}/invites`).catch(() => []);
  return t;
}

function teamHtml(p) {
  const t = teamCache[p.id];
  if (!t) return '<div class="pj-team muted">Đang tải…</div>';
  const canManage = t.my_role === 'owner' || ME?.admin;
  const canSplit = canManage || t.my_role === 'reviewer';
  const roleOptions = (cur) => Object.entries(ROLE_VI).map(([k, v]) => `<option value="${k}" ${cur === k ? 'selected' : ''}>${v}</option>`).join('');
  const members = t.members.map((m) => {
    const s = t.summary[m.user_id];
    return `<tr><td><b>${esc(m.name)}</b> <span class="muted">${esc(m.email)}</span></td>
      <td>${canManage ? `<select class="form-control" data-role="${esc(m.user_id)}">${roleOptions(m.role)}</select>` : ROLE_VI[m.role] || m.role}</td>
      <td class="num">${s ? `${s.approved}/${s.assigned} frame` : '—'}</td>
      <td>${canSplit ? `<label class="toggle-include-pending"><input type="checkbox" data-split="${esc(m.user_id)}" checked> Chia việc</label>` : ''}
          ${canManage ? `<button class="btn-action danger" data-act="member-remove" data-user="${esc(m.user_id)}">Gỡ</button>` : ''}</td></tr>`;
  }).join('');
  const pending = (t.invites || []).filter((i) => !i.accepted_by);
  const invites = pending.map((i) => `<li>${esc(i.email)} · ${ROLE_VI[i.role] || i.role} · <button class="linklike" data-act="copy" data-link="${esc(i.link)}">Sao chép link</button></li>`).join('');
  return `<div class="pj-team">
    ${!ME ? '<p class="muted"><a href="login.html">Đăng nhập</a> để mời thành viên và chia việc</p>' : ''}
    <table class="pj-team-table"><thead><tr><th>Thành viên</th><th>Vai trò</th><th class="num">Đã duyệt / Được giao</th><th></th></tr></thead>
      <tbody>${members || '<tr><td colspan="4" class="muted">Chưa có thành viên. Mọi tài khoản đã đăng nhập đều mở được dự án</td></tr>'}</tbody></table>
    <div class="pj-team-row">
      <span class="muted">${t.unassigned} frame chưa giao</span>
      ${canSplit ? `<button class="btn-action" data-act="split" title="Chia đều frame chưa duyệt cho người được chọn"><i class="ri-shuffle-line"></i> Chia việc</button>
        <button class="btn-action" data-act="split-reset" title="Bỏ phần đã giao và chia lại">Chia lại</button>` : ''}
    </div>
    ${canManage ? `<form class="pj-invite" data-invite>
      <input class="form-control" type="email" name="email" placeholder="Email người được mời" required>
      <select class="form-control" name="role">${roleOptions('annotator')}</select>
      <button class="btn-action primary" type="submit"><i class="ri-link"></i> Tạo link mời</button>
    </form>
    ${t.lastInvite ? `<div class="pj-invite-link">Link mời <b>${esc(t.lastInvite.email)}</b>${t.lastInvite.emailed ? ' (đã gửi email)' : ' (chưa gửi được email, hãy gửi link này)'}:
      <input class="form-control" type="text" readonly value="${esc(t.lastInvite.link)}" onclick="this.select()"> <button class="btn-action" data-act="copy" data-link="${esc(t.lastInvite.link)}">Sao chép</button></div>` : ''}
    ${invites ? `<details class="help-details"><summary>Lời mời chưa nhận (${pending.length})</summary><ul>${invites}</ul></details>` : ''}` : ''}
  </div>`;
}

async function loadMe() {
  try {
    const me = await fetch('/api/v1/auth/me').then((r) => r.json());
    ME = me.user;
    const box = $('pj-user');
    if (box) {
      box.innerHTML = ME
        ? `<i class="ri-user-line avatar-icon"></i><span class="user-name" title="${esc(ME.email)}">${esc(ME.name)}${ME.admin ? ' (quản trị)' : ''}</span>
           <button class="btn-action" id="pj-logout" type="button">Đăng xuất</button>`
        : '<i class="ri-user-line avatar-icon"></i><a class="user-name" href="login.html">Đăng nhập</a>';
      $('pj-logout')?.addEventListener('click', async () => { await fetch('/api/v1/auth/logout', { method: 'POST' }); location.href = 'login.html'; });
    }
    if (me.auth_required && !ME) location.replace(window.ALC ? ALC.loginUrl() : 'login.html');
    loadInvites();
  } catch { /* server cũ không có auth */ }
}

function render() {
  let list = [...projects];

  // 1. Search Query
  if (searchQuery.trim()) {
    const q = searchQuery.trim().toLowerCase();
    list = list.filter((p) => (p.name && p.name.toLowerCase().includes(q)) || (p.id && p.id.toLowerCase().includes(q)));
  }

  // 2. Status Filter
  if (filterStatus !== 'all') {
    list = list.filter((p) => p.status === filterStatus);
  }

  // 3. Sort Mode
  if (sortMode === 'newest') {
    list.sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0));
  } else if (sortMode === 'oldest') {
    list.sort((a, b) => new Date(a.created_at || 0) - new Date(b.created_at || 0));
  } else if (sortMode === 'name') {
    list.sort((a, b) => (a.name || '').localeCompare(b.name || ''));
  } else if (sortMode === 'frames') {
    list.sort((a, b) => (b.stats?.frames || 0) - (a.stats?.frames || 0));
  }

  const countEl = $('pj-count');
  if (countEl) countEl.textContent = projects.length ? `(${list.length}/${projects.length})` : '';

  const emptyEl = $('pj-empty');
  if (emptyEl) emptyEl.classList.toggle('hidden', list.length > 0);

  const itemsContainer = $('pj-items');
  if (itemsContainer) syncCards(itemsContainer, list);

  openLogs.forEach(loadLog);
}

// Chỉ dựng lại phần có nội dung đổi. Trước đây mỗi lần hỏi máy chủ (2 giây một lần khi có dự án đang chạy) cả danh
// sách bị thay mới: trang nháy, ô log về "Đang tải log…" và mất vị trí cuộn.
const cardCache = new Map(); // pid -> { shell, steps: [html] }

function fromHtml(html) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html.trim();
  return tpl.content.firstElementChild;
}

// Thay oldEl bằng newEl, giữ nội dung + vị trí cuộn của ô log
function swapKeepingState(oldEl, newEl) {
  const logs = [...oldEl.querySelectorAll('[data-logbox]')].map((a) => [a.dataset.logbox, a.textContent, a.scrollTop]);
  oldEl.replaceWith(newEl);
  for (const [key, text, top] of logs) {
    const box = newEl.matches(`[data-logbox="${CSS.escape(key)}"]`) ? newEl : newEl.querySelector(`[data-logbox="${CSS.escape(key)}"]`);
    if (box) { box.textContent = text; box.scrollTop = top; }
  }
}

function syncCards(container, list) {
  const old = new Map([...container.children].map((el) => [el.dataset.id, el]));
  let prevEl = null;
  for (const p of list) {
    const steps = p.steps.map((s) => stepHtml(p, s));
    const shell = cardHtml(p, '');
    const cached = cardCache.get(p.id);
    let el = old.get(p.id);
    old.delete(p.id);
    const items = el ? el.querySelectorAll('.pipeline-steps > li') : [];
    if (el && cached && cached.shell === shell && cached.steps.length === steps.length && items.length === steps.length) {
      steps.forEach((html, i) => { if (html !== cached.steps[i]) swapKeepingState(items[i], fromHtml(html)); });
    } else {
      const fresh = fromHtml(cardHtml(p, steps.join('')));
      if (el) swapKeepingState(el, fresh);
      el = fresh;
    }
    cardCache.set(p.id, { shell, steps });
    const want = prevEl ? prevEl.nextElementSibling : container.firstElementChild;
    if (want !== el) container.insertBefore(el, want);
    prevEl = el;
  }
  old.forEach((el, id) => { el.remove(); cardCache.delete(id); });
}

// ---------- Sắp xếp & Lọc toolbar ----------

const sortBtn = $('projectSortBtn');
const sortMenu = $('projectSortMenu');
const sortLabel = $('projectSortLabel');

if (sortBtn && sortMenu) {
  sortBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    sortMenu.style.display = sortMenu.style.display === 'block' ? 'none' : 'block';
    if (filterMenu) filterMenu.style.display = 'none';
  });

  sortMenu.addEventListener('click', (e) => {
    const a = e.target.closest('a[data-sort]');
    if (!a) return;
    sortMode = a.dataset.sort;
    if (sortLabel) sortLabel.textContent = `Sắp xếp: ${a.textContent}`;
    sortMenu.style.display = 'none';
    render();
  });
}

const filterBtn = $('projectFilterBtn');
const filterMenu = $('projectFilterMenu');
const filterLabel = $('projectFilterLabel');

if (filterBtn && filterMenu) {
  filterBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    filterMenu.style.display = filterMenu.style.display === 'block' ? 'none' : 'block';
    if (sortMenu) sortMenu.style.display = 'none';
  });

  filterMenu.addEventListener('click', (e) => {
    const a = e.target.closest('a[data-filter]');
    if (!a) return;
    filterStatus = a.dataset.filter;
    if (filterLabel) filterLabel.textContent = `Lọc: ${a.textContent}`;
    filterMenu.style.display = 'none';
    render();
  });
}

document.addEventListener('click', () => {
  if (sortMenu) sortMenu.style.display = 'none';
  if (filterMenu) filterMenu.style.display = 'none';
});

const searchInput = $('projectSearchInput');
if (searchInput) {
  searchInput.addEventListener('input', (e) => {
    searchQuery = e.target.value;
    render();
  });
}

const clearFiltersBtn = $('btnClearProjectFilters');
if (clearFiltersBtn) {
  clearFiltersBtn.addEventListener('click', () => {
    searchQuery = '';
    sortMode = 'newest';
    filterStatus = 'all';
    if (searchInput) searchInput.value = '';
    if (sortLabel) sortLabel.textContent = 'Sắp xếp: Mới nhất';
    if (filterLabel) filterLabel.textContent = 'Lọc: Tất cả';
    render();
  });
}

// ---------- Tải Logs & Exports ----------

async function loadLog(key) {
  const [pid, step] = key.split('/');
  const box = document.querySelector(`[data-logbox="${CSS.escape(key)}"]`);
  if (!box) return;
  try {
    const r = await api(`/${encodeURIComponent(pid)}/log/${encodeURIComponent(step)}?lines=60`);
    const text = r.lines.join('\n') || '(chưa có log)';
    if (box.textContent === text) return;
    // chỉ tự cuộn xuống cuối khi người dùng đang ở cuối (hoặc lần nạp đầu), để đọc lại phần trên không bị giật
    const follow = box.textContent === 'Đang tải log…' || box.scrollHeight - box.scrollTop - box.clientHeight < 24;
    box.textContent = text;
    if (follow) box.scrollTop = box.scrollHeight;
  } catch (e) { box.textContent = e.message; }
}

async function load() {
  try {
    projects = await api('');
    loadTrash();
    loadInvites();
    render();
  } catch (e) {
    toast('Không tải được danh sách dự án: ' + e.message, true);
  }
  schedule();
}

function schedule() {
  clearTimeout(pollTimer);
  const busy = projects.some((p) => p.status === 'queued' || p.status === 'processing');
  pollTimer = setTimeout(load, busy ? 2000 : 10000);
}

const itemsContainer = $('pj-items');
if (itemsContainer) {
  itemsContainer.addEventListener('click', async (e) => {
    const logBtn = e.target.closest('[data-log]');
    if (logBtn) {
      const key = logBtn.dataset.log;
      if (openLogs.has(key)) openLogs.delete(key); else openLogs.add(key);
      render();
      return;
    }
    const link = e.target.closest('a.disabled');
    if (link) { e.preventDefault(); toast('Dự án chưa có nhãn', true); return; }
    const btn = e.target.closest('[data-act]');
    if (!btn) return;
    const card = btn.closest('.project-card-full');
    if (!card) return;
    const pid = card.dataset.id;
    const p = projects.find((x) => x.id === pid);
    const act = btn.dataset.act;

    try {
      if (act === 'team') {
        if (openTeam.has(pid)) openTeam.delete(pid);
        else { openTeam.add(pid); loadTeam(pid).then(render).catch((err) => toast(err.message, true)); }
        render();
      } else if (act === 'copy') {
        await navigator.clipboard.writeText(btn.dataset.link).then(() => toast('Đã sao chép link mời'), () => toast('Không sao chép được, hãy sao chép thủ công', true));
      } else if (act === 'member-remove') {
        if (!(await uiConfirm('Các frame đã giao cho người này sẽ trở về chưa giao.', { title: 'Gỡ thành viên?', okText: 'Gỡ', danger: true }))) return;
        await api(`/${encodeURIComponent(pid)}/members/${encodeURIComponent(btn.dataset.user)}`, { method: 'DELETE' });
        await loadTeam(pid);
        render();
      } else if (act === 'split' || act === 'split-reset') {
        const ids = [...card.querySelectorAll('[data-split]:checked')].map((c) => c.dataset.split);
        if (!ids.length) { toast('Chọn ít nhất một thành viên', true); return; }
        const r = await api(`/${encodeURIComponent(pid)}/split`, { method: 'POST', body: { user_ids: ids, keep_existing: act === 'split' } });
        toast(`Đã chia ${Object.keys(r.assignments).length} frame cho ${ids.length} người`);
        await loadTeam(pid);
        render();
      } else if (act === 'run') {
        await api(`/${encodeURIComponent(pid)}/run`, { method: 'POST' });
        toast('Đang chạy lại');
        load();
      } else if (act === 'delete') {
        const name = p?.name || pid;
        const typed = await uiPrompt(`Dự án sẽ vào Thùng rác và khôi phục được trong 7 ngày.\nNhập tên dự án để xác nhận: ${name}`, '',
          { title: `Xoá dự án “${name}”?`, okText: 'Xoá', danger: true });
        if (typed === null) return;
        if (typed.trim() !== name.trim()) { toast('Tên không khớp, chưa xoá', true); return; }
        await api(`/${encodeURIComponent(pid)}?confirm=${encodeURIComponent(typed.trim())}`, { method: 'DELETE' });
        toast('Đã chuyển vào Thùng rác');
        load();
      }
    } catch (err) {
      if (err.code === 'PROJECT_NOT_FOUND') { // người khác vừa xoá: gỡ thẻ, báo
        projects = projects.filter((x) => x.id !== pid);
        toast('Dự án đã bị xoá', true);
      } else toast(err.message, true);
      render();
    }
  });
}
// Quay lại tab / cửa sổ: tải lại ngay (người khác có thể đã xoá hoặc sửa dự án)
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
window.addEventListener('focus', () => load());

if (itemsContainer) {
  itemsContainer.addEventListener('submit', async (e) => {
    const form = e.target.closest('[data-invite]');
    if (!form) return;
    e.preventDefault();
    const pid = form.closest('.project-card-full').dataset.id;
    try {
      const r = await api(`/${encodeURIComponent(pid)}/invites`, { method: 'POST', body: { email: form.email.value.trim(), role: form.role.value } });
      toast(r.emailed ? `Đã gửi lời mời tới ${r.email}` : `Đã tạo link mời cho ${r.email}`);
      await loadTeam(pid);
      teamCache[pid].lastInvite = r;
      render();
    } catch (err) { toast(err.message, true); }
  });
  itemsContainer.addEventListener('change', async (e) => {
    const sel = e.target.closest('[data-role]');
    if (!sel) return;
    const pid = sel.closest('.project-card-full').dataset.id;
    try {
      await api(`/${encodeURIComponent(pid)}/members`, { method: 'POST', body: { user_id: sel.dataset.role, role: sel.value } });
      toast('Đã đổi vai trò');
      await loadTeam(pid);
      render();
    } catch (err) { toast(err.message, true); }
  });
}
loadMe();

// Kiểm tra môi trường hệ thống
async function checkEnv() {
  try {
    const env = await api('/env');
    const box = $('pj-env');
    if (!box) return;
    const parts = [];
    if (env.remote) { // máy chủ web không chạy model: báo theo máy xử lý (GPU) đang nối
      if (!env.workers) parts.push('<b><i class="ri-information-line"></i> Máy xử lý (GPU) đang tắt.</b> Dự án mới sẽ chờ tới khi máy bật lại. Dự án đã xong vẫn xem và sửa được.');
      else if (env.missing_2d?.length) parts.push(`<b><i class="ri-alert-line"></i> Máy xử lý thiếu thư viện cho mô hình 2D:</b> <code>${env.missing_2d.map(esc).join(', ')}</code>. Dự án mới sẽ lỗi tới khi cài đủ.`);
      else if (env.mm3d === false) parts.push('<b><i class="ri-information-line"></i> Máy xử lý chưa có môi trường 3D.</b> Dữ liệu LiDAR chỉ được gán nhãn 2D.');
      box.innerHTML = parts.map((x) => `<p>${x}</p>`).join('');
      box.classList.toggle('hidden', !parts.length);
      box.classList.toggle('warn-only', !(env.workers && env.missing_2d?.length));
      return;
    }
    if (env.missing_core?.length) {
      parts.push(`<b><i class="ri-error-warning-line"></i> Thiếu thư viện:</b> Python của máy chủ (<code>${esc(env.python)}</code>) chưa có
        <code>${env.missing_core.map(esc).join(', ')}</code>. Chạy <code>python -m pip install -r requirements.txt</code>
        rồi khởi động lại máy chủ.`);
    }
    if (env.missing_2d?.length) {
      parts.push(`<b><i class="ri-alert-line"></i> Không chạy được mô hình 2D:</b> Python của máy chủ (<code>${esc(env.python)}</code>) thiếu
        <code>${env.missing_2d.map(esc).join(', ')}</code>. Cài bằng <code>pip install -r requirements-ml.txt</code>
        rồi khởi động lại máy chủ, hoặc chạy bằng Python đã cài sẵn:
        <code>&lt;python đó&gt; -m uvicorn src.main:app</code>. Sau đó bấm <b>Thử lại</b> ở dự án lỗi.`);
    }
    if (!env.mm3d_python) {
      parts.push('<b><i class="ri-information-line"></i> Chưa cấu hình môi trường 3D</b> (<code>.venv-mm3d</code>, xem tools3d/README.md). Dữ liệu LiDAR chỉ được gán nhãn 2D.');
    }
    box.innerHTML = parts.map((x) => `<p>${x}</p>`).join('');
    box.classList.toggle('hidden', !parts.length);
    box.classList.toggle('warn-only', !env.missing_2d?.length && !env.missing_core?.length);
  } catch { /* máy chủ cũ không có /env */ }
}

checkEnv();
setInterval(() => { if (!document.hidden) checkEnv(); }, 15000);

load();


// ---------- Thùng rác: dự án đã xoá, khôi phục được 7 ngày (chỉ owner / admin thấy) ----------
let trash = [];
// ---------- Lời mời cho tôi: nhận ngay trong app (không cần mở link mời) ----------
const ROLE_NAME = { owner: 'chủ dự án', reviewer: 'người duyệt', annotator: 'người gán nhãn' };
let myInvites = [];
async function loadInvites() {
  const box = $('pj-invites');
  if (!box || !ME) return;
  try { myInvites = await fetch('/api/v1/auth/invites').then((r) => (r.ok ? r.json() : [])); } catch { myInvites = []; }
  box.classList.toggle('hidden', !myInvites.length);
  box.innerHTML = myInvites.map((i) => `<div class="pj-invite-row" data-token="${esc(i.token)}">
      <i class="ri-mail-open-line"></i>
      <span>${i.invited_by ? `<b>${esc(i.invited_by)}</b> mời bạn tham gia` : 'Bạn được mời tham gia'} dự án <b>“${esc(i.project)}”</b> · ${ROLE_NAME[i.role] || esc(i.role)}</span>
      <span class="card-actions-spacer"></span>
      <button class="btn-action primary" data-accept>Tham gia</button>
    </div>`).join('');
}
$('pj-invites')?.addEventListener('click', async (e) => {
  const btn = e.target.closest('[data-accept]');
  const row = e.target.closest('[data-token]');
  if (!btn || !row) return;
  btn.disabled = true;
  try {
    const r = await fetch(`/api/v1/invites/${encodeURIComponent(row.dataset.token)}/accept`, { method: 'POST' });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d?.detail?.message || `HTTP ${r.status}`);
    toast('Đã tham gia dự án');
    load();
  } catch (err) { toast(err.message, true); btn.disabled = false; loadInvites(); }
});

async function loadTrash() {
  try { trash = await api('/trash'); } catch { trash = []; }
  renderTrash();
}
function renderTrash() {
  let box = $('pj-trash');
  if (!box) {
    box = document.createElement('details');
    box.id = 'pj-trash';
    box.className = 'pj-trash';
    $('pj-items')?.insertAdjacentElement('afterend', box);
    box.addEventListener('click', onTrashClick);
  }
  box.classList.toggle('hidden', !trash.length);
  const open = box.open;
  const days = (t) => Math.max(0, Math.ceil((new Date(t.expires_at) - Date.now()) / 86400000));
  box.innerHTML = `<summary><i class="ri-delete-bin-line"></i> Thùng rác (${trash.length})</summary>
    ${trash.map((t) => `<div class="pj-trash-row" data-tid="${esc(t.id)}">
      <span class="pj-trash-name">${esc(t.name)}</span>
      <span class="muted">Xoá lúc ${fmtDate(t.deleted_at)}${t.deleted_by?.name ? ` bởi ${esc(t.deleted_by.name)}` : ''} · còn ${days(t)} ngày</span>
      <span class="card-actions-spacer"></span>
      <button class="btn-action" data-trash="restore"><i class="ri-arrow-go-back-line"></i> Khôi phục</button>
      <button class="btn-action danger" data-trash="purge"><i class="ri-close-circle-line"></i> Xoá hẳn</button>
    </div>`).join('')}`;
  box.open = open;
}
async function onTrashClick(e) {
  const btn = e.target.closest('[data-trash]');
  const row = e.target.closest('[data-tid]');
  if (!btn || !row) return;
  const t = trash.find((x) => x.id === row.dataset.tid);
  try {
    if (btn.dataset.trash === 'restore') {
      await api(`/trash/${encodeURIComponent(row.dataset.tid)}/restore`, { method: 'POST' });
      toast(`Đã khôi phục “${t?.name || row.dataset.tid}”`);
    } else {
      if (!(await uiConfirm('Thao tác này không hoàn tác được.', { title: `Xoá hẳn “${t?.name || row.dataset.tid}”?`, okText: 'Xoá hẳn', danger: true }))) return;
      await api(`/trash/${encodeURIComponent(row.dataset.tid)}`, { method: 'DELETE' });
      toast('Đã xoá hẳn');
    }
    load();
  } catch (err) { toast(err.message, true); loadTrash(); }
}
