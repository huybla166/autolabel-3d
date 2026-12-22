/* AutoLabel — trang Xuất dữ liệu của một dự án (API thật /api/v1/projects/{id}/export). */
'use strict';

(() => {
  const $ = (id) => document.getElementById(id);
  const esc = ALC.esc;
  let pid = '';
  let project = null;
  const FORMATS_2D = new Set(['coco', 'yolo', 'yolo_seg', 'voc', 'cvat']);

  function toast(msg, error = false) {
    const el = document.createElement('div');
    el.className = `toast toast-${error ? 'danger' : 'success'}`;
    el.innerHTML = `<i class="${error ? 'ri-error-warning-fill' : 'ri-checkbox-circle-fill'}"></i> <span>${esc(msg)}</span>`;
    $('toastContainer').appendChild(el);
    setTimeout(() => el.remove(), error ? 6000 : 3000);
  }
  async function getJson(url, opts) {
    const r = await fetch(url, opts);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) { const e = new Error(d?.detail?.message || `HTTP ${r.status}`); e.code = d?.detail?.code; throw e; }
    return d;
  }
  const fmtSize = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);

  async function pickProject() {
    const want = new URLSearchParams(location.search).get('project');
    if (want) return want;
    const list = await getJson('/api/v1/projects').catch(() => []);
    let last = '';
    try { last = localStorage.getItem('lastProject') || ''; } catch { /* private mode */ }
    if (list.some((p) => p.id === last)) return last;
    return [...list].sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)))[0]?.id || '';
  }

  async function loadList() {
    const files = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}/exports`).catch(() => []);
    $('exportList').innerHTML = files.length
      ? files.map((f) => `<div class="ex-row"><i class="ri-file-zip-line"></i><span class="ex-name">${esc(f.file)}</span>
          <span class="muted">${fmtSize(f.size)}</span><a class="btn-default ex-dl" href="${esc(f.url)}" download>Tải về</a></div>`).join('')
      : '<span class="muted">Chưa có file nào</span>';
  }

  async function doExport() {
    const btn = $('btnDoExport');
    btn.disabled = true;
    const fmt = $('exportFormat').value;
    try {
      const q = new URLSearchParams({ format: fmt, include_pending: $('includePending').checked && !FORMATS_2D.has(fmt) ? 'true' : 'false' });
      const r = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}/export?${q}`, { method: 'POST' });
      const miss = r.images_missing ? `, thiếu ${r.images_missing} ảnh đang làm mờ` : '';
      toast(r.duplicate ? `Nhãn không đổi, dùng lại ${r.file}` : `Đã xuất ${r.frames ?? ''} frame${miss}`.replace('  ', ' '));
      await loadList();
    } catch (e) {
      if (!ALC.goneIfMissing(e.code)) toast(e.message, true);
    } finally { btn.disabled = false; }
  }

  async function init() {
    await ALC.requireLogin();
    ALC.renderUser($('userBox'));
    pid = await pickProject();
    if (!pid) { $('exportCard').innerHTML = '<div class="fr-empty">Chưa có dự án để xuất</div>'; return; }
    try { project = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}`); } catch (e) {
      if (!ALC.goneIfMissing(e.code)) toast(e.message, true);
      return;
    }
    $('projectName').textContent = project.name;
    $('backLink').href = `frames.html?project=${encodeURIComponent(pid)}`;
    document.title = `Xuất dữ liệu — ${project.name} — AutoLabel`;
    const has3d = !!project.stats?.has_lidar;
    const modes = ALC.projectModes(project);
    const has2d = modes.includes('image') || modes.includes('video');
    // Định dạng không hợp với dữ liệu của dự án: bỏ hẳn khỏi danh sách (không để mờ)
    for (const o of [...$('exportFormat').options]) if (FORMATS_2D.has(o.value) ? !has2d : !has3d) o.remove();
    if (has3d) $('exportFormat').value = 'nuscenes';
    $('exportSub').textContent = has3d
      ? `Chỉ xuất frame đã duyệt.${has2d ? ' Có định dạng cho cả nhãn 2D và 3D.' : ''}`
      : 'Chỉ xuất frame đã duyệt.';
    const sync = () => { $('pendingRow').classList.toggle('hidden', FORMATS_2D.has($('exportFormat').value)); };
    $('exportFormat').addEventListener('change', sync);
    sync();
    $('btnDoExport').addEventListener('click', doExport);
    loadList();
  }

  init();
})();
