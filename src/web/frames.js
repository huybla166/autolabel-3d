/* AutoLabel — trang Frame của một dự án: danh sách frame thật (ảnh đã làm mờ, trạng thái, rủi ro, người được giao). */
'use strict';

(() => {
  const $ = (id) => document.getElementById(id);
  const esc = ALC.esc;
  const STATUS = { auto: 'Chưa mở', editing: 'Đang sửa', rejected: 'Bị trả lại', approved: 'Đã duyệt' };
  const KIND = { video: 'Video', images: 'Ảnh', nuscenes: 'nuScenes', kitti: 'KITTI', lidar_cam: 'LiDAR + camera' };
  const ROLE = { owner: 'chủ dự án', reviewer: 'người duyệt', annotator: 'người gán nhãn' };
  let pid = '';
  let project = null;
  let me = null;
  let frames = [];
  let presence = { assignments: {}, users: {}, locks: {} };
  let videos = {}; // video_id -> tên file (dự án video)
  let classes = {};

  function toast(msg, error = false) {
    const box = $('toastContainer');
    const el = document.createElement('div');
    el.className = `toast toast-${error ? 'danger' : 'success'}`;
    el.innerHTML = `<i class="${error ? 'ri-error-warning-fill' : 'ri-checkbox-circle-fill'}"></i> <span>${esc(msg)}</span>`;
    box.appendChild(el);
    setTimeout(() => el.remove(), error ? 6000 : 3000);
  }

  async function getJson(url, opts) {
    const r = await fetch(url, opts);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      const err = new Error(d?.detail?.message || `HTTP ${r.status}`);
      err.code = d?.detail?.code;
      err.status = r.status;
      throw err;
    }
    return d;
  }

  // Không có ?project=: dự án vừa xem, không thì dự án mới nhất; chưa có dự án nào thì báo
  async function pickProject() {
    const want = new URLSearchParams(location.search).get('project');
    if (want) return want;
    const list = await getJson('/api/v1/projects').catch(() => []);
    let last = '';
    try { last = localStorage.getItem('lastProject') || ''; } catch { /* private mode */ }
    if (list.some((p) => p.id === last)) return last;
    const newest = [...list].sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)))[0];
    return newest?.id || '';
  }

  // Link mở workspace đúng frame: dự án video mở tab Video, ảnh / LiDAR mở tab ảnh 2D
  const modes = () => (window.projectModes ? window.projectModes(project) : ['image']);
  const isVideo = () => modes().includes('video');
  function openUrl(fid) {
    const q = new URLSearchParams({ project: pid });
    if (fid) { q.set('mode', isVideo() ? 'video' : 'image'); q.set('frame', fid); }
    return `index.html?${q}`;
  }

  function renderProject(owner) {
    $('projectTitle').textContent = project.name;
    document.title = `${project.name} — Frame — AutoLabel`;
    const day = project.created_at ? new Date(project.created_at).toLocaleDateString('vi-VN') : '';
    const meta = [KIND[project.kind] || project.kind, day && `Tạo ngày ${day}`, owner && `Chủ dự án: ${owner}`].filter(Boolean);
    const myRole = (project.members || []).find((m) => m.user_id === me?.id)?.role;
    if (myRole) meta.push(`Vai trò: ${ROLE[myRole] || myRole}`);
    $('projectMeta').innerHTML = meta.map((t, i) => (i === 0 ? `<span class="fr-badge">${esc(t)}</span>` : `<span>${esc(t)}</span>`)).join('<span class="fr-dot">·</span>');
    const canRename = me?.admin || myRole === 'owner' || !me;
    $('btnRename').classList.toggle('hidden', !canRename);
    $('btnOpenWorkspace').href = openUrl();
    $('btnExport').href = `export.html?project=${encodeURIComponent(pid)}`;
    $('navExport').href = $('btnExport').href;
  }

  function renderStats() {
    const n = frames.length;
    const by = (s) => frames.filter((f) => f.status === s).length;
    const mine = me ? frames.filter((f) => presence.assignments[f.frame_id] === me.id).length : 0;
    const items = [[n, 'frame'], [by('approved'), 'đã duyệt'], [by('editing'), 'đang sửa'], [by('rejected'), 'bị trả lại'], [by('auto'), 'chưa mở']];
    if (me && mine) items.push([mine, 'giao cho bạn']);
    $('projectStats').innerHTML = items.map(([v, t]) => `<div class="fr-stat"><b>${v}</b><span>${t}</span></div>`).join('');
  }

  function canEdit() {
    if (!me) return true;
    return me.admin || (project.members || []).some((m) => m.user_id === me.id);
  }
  function renderClasses() {
    const entries = Object.entries(classes || {});
    $('classChips').innerHTML = `<span class="fr-classes-label">Lớp nhãn</span>${entries.map(([k, c]) => `<span class="label-chip" style="background:${esc(c)}">${esc(k)}</span>`).join('')}`
      + (canEdit() ? '<button type="button" class="fr-add-class" id="btnAddClass"><i class="ri-add-line"></i> Thêm nhãn</button>' : '');
    $('btnAddClass')?.addEventListener('click', addClass);
  }
  async function addClass() {
    const name = await uiPrompt('Tên nhãn mới, vd: xe ba gac', '', { title: 'Thêm nhãn' });
    if (!name || !name.trim()) return;
    try {
      const r = await getJson(`/p/${encodeURIComponent(pid)}/api/v1/classes`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }),
      });
      classes[r.name] = r.color;
      renderClasses();
      toast(`Đã thêm ${r.name}, gán nhãn lại để mô hình tìm lớp này`);
    } catch (e) { toast(e.message, true); }
  }

  function filtered() {
    const q = $('search').value.trim().toLowerCase();
    const st = $('statusFilter').value;
    const who = $('whoFilter').value;
    let list = frames.filter((f) => (!q || f.frame_id.toLowerCase().includes(q))
      && (st === 'all' || f.status === st)
      && (who === 'all' || (who === 'me' ? presence.assignments[f.frame_id] === me?.id : !presence.assignments[f.frame_id])));
    const sort = $('sort').value;
    if (sort === 'risk') list = list.sort((a, b) => (a.status === 'approved') - (b.status === 'approved') || b.frame_risk - a.frame_risk);
    else if (sort === 'pending') list = list.sort((a, b) => b.pending - a.pending);
    else list = list.sort((a, b) => a.frame_id.localeCompare(b.frame_id));
    return list;
  }

  function render() {
    const list = filtered();
    $('count').textContent = `${list.length}/${frames.length} frame`;
    const box = $('tasksList');
    if (!frames.length) {
      const busy = project.status === 'queued' || project.status === 'processing';
      box.innerHTML = `<div class="fr-empty">${busy ? 'Đang xử lý, frame sẽ hiện khi có nhãn' : 'Dự án chưa có frame nào'}</div>`;
      return;
    }
    if (!list.length) { box.innerHTML = '<div class="fr-empty">Không có frame khớp bộ lọc</div>'; return; }
    box.innerHTML = isVideo() ? videoCards(list) : list.map(frameCard).join('');
  }

  const imgUrl = (fid) => `/p/${encodeURIComponent(pid)}/api/v1/frames/${encodeURIComponent(fid)}/image`;
  const whoOf = (fid) => {
    const who = presence.assignments[fid];
    return who ? (who === me?.id ? 'bạn' : presence.users[who] || who) : '';
  };
  const riskHtml = (c, pending) => `<div class="fr-risk"><span class="dot high"></span>${c.high || 0} cao <span class="dot medium"></span>${c.medium || 0} trung bình <span class="dot low"></span>${c.low || 0} thấp
    <span class="fr-pending">${pending ? `${pending} box chờ` : 'xong'}</span></div>`;

  // Ảnh rời: mỗi frame một thẻ, tên frame là link mở đúng frame đó
  function frameCard(f) {
    const whoName = whoOf(f.frame_id);
    const lock = presence.locks[f.frame_id];
    const done = f.n_objects ? Math.round(100 * (f.n_objects - f.pending) / f.n_objects) : 100;
    return `<div class="task-card fr-card" data-fid="${esc(f.frame_id)}">
      <a class="fr-thumb" href="${openUrl(f.frame_id)}"><img src="${imgUrl(f.frame_id)}" alt="" loading="lazy" onerror="this.parentElement.classList.add('noimg');this.remove()"></a>
      <div class="task-info">
        <div class="task-title"><a class="mono fr-link" href="${openUrl(f.frame_id)}">${esc(f.frame_id)}</a><span class="fr-status ${esc(f.status)}">${STATUS[f.status] || f.status}</span>
          ${lock && lock.user_id !== me?.id ? `<span class="fr-lock" title="Có người đang mở">🔒 ${esc(lock.name || '')}</span>` : ''}</div>
        <div class="task-sub">${whoName ? `Giao cho <b>${esc(whoName)}</b>` : 'Chưa giao'}${f.propagated_from ? ` · nhãn lan truyền từ ${esc(f.propagated_from)}` : ''}</div>
        ${riskHtml(f.counts || {}, f.pending)}
        <div class="task-progress-bar"><div class="task-progress-fill" style="width:${done}%;background:${f.status === 'approved' ? '#52c41a' : 'var(--primary)'}"></div></div>
      </div>
      <div class="task-right"><a class="btn-open" href="${openUrl(f.frame_id)}">Mở</a></div>
    </div>`;
  }

  // Video: một thẻ cho cả video với một ảnh đại diện; từng frame là link số thứ tự (gọn, không lặp 120 ảnh giống nhau)
  function videoCards(list) {
    const groups = new Map();
    for (const f of frames) { if (!groups.has(f.scene)) groups.set(f.scene, []); groups.get(f.scene).push(f); }
    const shown = new Set(list.map((f) => f.frame_id));
    return [...groups.entries()].filter(([, fs]) => fs.some((f) => shown.has(f.frame_id))).map(([scene, fs]) => {
      fs.sort((a, b) => a.index - b.index);
      const rep = fs[Math.floor(fs.length / 2)];
      const start = fs.find((f) => f.status !== 'approved') || fs[0];
      const by = (s) => fs.filter((f) => f.status === s).length;
      const c = fs.reduce((acc, f) => { for (const k of ['high', 'medium', 'low']) acc[k] += f.counts?.[k] || 0; return acc; }, { high: 0, medium: 0, low: 0 });
      const pending = fs.reduce((n, f) => n + (f.pending || 0), 0);
      const nObj = fs.reduce((n, f) => n + (f.n_objects || 0), 0);
      const done = nObj ? Math.round(100 * (nObj - pending) / nObj) : 100;
      const name = videos[scene] || (groups.size === 1 ? project.name : scene);
      const links = fs.filter((f) => shown.has(f.frame_id)).map((f) => {
        const i = fs.indexOf(f) + 1;
        const title = `${f.frame_id} · ${STATUS[f.status] || f.status}${f.pending ? ` · ${f.pending} box chờ` : ''}${whoOf(f.frame_id) ? ` · giao cho ${whoOf(f.frame_id)}` : ''}`;
        return `<a class="fr-num ${esc(f.status)}" href="${openUrl(f.frame_id)}" title="${esc(title)}">${i}</a>`;
      }).join('');
      const nShown = fs.filter((f) => shown.has(f.frame_id)).length;
      return `<div class="task-card fr-card fr-video">
        <a class="fr-thumb" href="${openUrl(start.frame_id)}"><img src="${imgUrl(rep.frame_id)}" alt="" loading="lazy" onerror="this.parentElement.classList.add('noimg');this.remove()"></a>
        <div class="task-info">
          <div class="task-title"><a class="fr-link" href="${openUrl(start.frame_id)}">${esc(name)}</a></div>
          <div class="task-sub">${fs.length} frame · ${by('approved')} đã duyệt · ${by('editing')} đang sửa${by('rejected') ? ` · ${by('rejected')} bị trả lại` : ''} · ${by('auto')} chưa mở</div>
          ${riskHtml(c, pending)}
          <div class="task-progress-bar"><div class="task-progress-fill" style="width:${done}%"></div></div>
          <details class="fr-frames"><summary>Các frame (${nShown})</summary><div class="fr-nums">${links}</div></details>
        </div>
        <div class="task-right"><a class="btn-open" href="${openUrl(start.frame_id)}">Mở</a></div>
      </div>`;
    }).join('') || '<div class="fr-empty">Không có frame khớp bộ lọc</div>';
  }

  async function load() {
    const [list, pres] = await Promise.all([
      getJson(`/p/${encodeURIComponent(pid)}/api/v1/frames`),
      getJson(`/p/${encodeURIComponent(pid)}/api/v1/presence`).catch(() => null),
    ]);
    frames = list;
    if (pres) presence = { assignments: pres.assignments || {}, users: pres.users || {}, locks: pres.locks || {} };
    renderStats();
    render();
  }

  async function rename() {
    const name = await uiPrompt('Tên mới của dự án', project.name, { title: 'Đổi tên dự án' });
    if (!name || !name.trim() || name.trim() === project.name) return;
    try {
      project = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: name.trim() }),
      });
      renderProject();
      toast('Đã đổi tên dự án');
    } catch (e) { toast(e.message, true); }
  }

  async function init() {
    me = (await ALC.requireLogin()).user || null;
    ALC.renderUser($('userBox'));
    pid = await pickProject();
    if (!pid) {
      $('projectCard').innerHTML = '<div class="fr-empty">Chưa có dự án nào. <a href="projects.html">Tạo dự án</a> để bắt đầu.</div>';
      document.querySelector('.toolbar-row').classList.add('hidden');
      return;
    }
    try {
      project = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}`);
    } catch (e) {
      if (!ALC.goneIfMissing(e.code)) toast(e.message, true);
      return;
    }
    try { localStorage.setItem('lastProject', pid); } catch { /* private mode */ }
    if (!new URLSearchParams(location.search).get('project')) history.replaceState(null, '', `frames.html?project=${encodeURIComponent(pid)}`);
    let owner = '';
    const ownerId = (project.members || []).find((m) => m.role === 'owner')?.user_id;
    if (ownerId) {
      const t = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}/members`).catch(() => null);
      owner = t?.members?.find((m) => m.user_id === ownerId)?.name || '';
    }
    renderProject(owner);
    getJson(`/p/${encodeURIComponent(pid)}/api/v1/config`).then((c) => { classes = c.classes || {}; renderClasses(); }).catch(() => {});
    if (isVideo()) {
      getJson(`/p/${encodeURIComponent(pid)}/api/v1/videos`).then((vs) => { videos = Object.fromEntries(vs.map((v) => [v.video_id, v.name])); render(); }).catch(() => {});
    }
    $('btnRename').addEventListener('click', rename);
    $('projectTitle').addEventListener('dblclick', () => { if (!$('btnRename').classList.contains('hidden')) rename(); });
    ['search', 'statusFilter', 'whoFilter', 'sort'].forEach((id) => $(id).addEventListener('input', render));
    if (!me) $('whoFilter').querySelector('option[value="me"]').remove();
    try { await load(); } catch (e) {
      if (!ALC.goneIfMissing(e.code)) toast(e.message, true);
      return;
    }
    // Người khác sửa / xoá dự án trong lúc xem: tải lại định kỳ
    setInterval(async () => {
      if (document.hidden) return;
      try {
        project = await getJson(`/api/v1/projects/${encodeURIComponent(pid)}`);
        await load();
      } catch (e) { ALC.goneIfMissing(e.code); }
    }, 20000);
  }

  init();
})();
