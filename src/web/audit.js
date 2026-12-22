/* AutoLabel — trang Nhật ký bảo mật: ai đăng nhập, tải lên, xoá, xuất… (admin xem hết, owner xem dự án của mình). */
'use strict';

(() => {
  const $ = (id) => document.getElementById(id);
  const esc = ALC.esc;
  let actions = {};
  let all = [];

  const fmt = (iso) => {
    const d = new Date(iso);
    const p2 = (v) => String(v).padStart(2, '0');
    return isNaN(d) ? iso : `${p2(d.getDate())}/${p2(d.getMonth() + 1)} ${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  };
  const size = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);

  function detail(e) {
    const d = e.detail || {};
    const out = [];
    if (d.files) out.push(`${d.n_files} file, ${size(d.total_bytes || 0)}: ${d.files.slice(0, 3).map((f) => `${f.name} (${size(f.bytes)})`).join(', ')}${d.n_files > 3 ? '…' : ''}`);
    if (d.frame) out.push(`frame ${d.frame}${d.model3d ? ` (3D ${d.model3d})` : ''}`);
    if (d.format) out.push(`${d.format}${d.include_pending ? ', kèm chưa duyệt' : ''}${d.file ? ` → ${d.file}` : ''}`);
    if (d.invited) out.push(`${d.invited} (${d.invited_role})`);
    if (d.member) out.push(d.member + (d.new_role ? `: ${d.old_role || 'mới'} → ${d.new_role}` : ''));
    if (d.joined_role) out.push(`vai trò ${d.joined_role}`);
    if (d.old) out.push(`tên cũ: ${d.old}`);
    if (d.name) out.push(d.name);
    if (d.email) out.push(d.email);
    if (d.expires_at) out.push(`khôi phục được đến ${fmt(d.expires_at)}`);
    return out.join(' · ');
  }

  async function load() {
    const q = new URLSearchParams({ limit: '2000' });
    if ($('fProject').value) q.set('project', $('fProject').value);
    if ($('fUser').value.trim()) q.set('user', $('fUser').value.trim());
    if ($('fAction').value) q.set('action', $('fAction').value);
    const r = await fetch(`/api/v1/audit?${q}`);
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      $('rows').innerHTML = `<tr><td colspan="6" class="au-empty">${esc(d.detail?.message || 'Không xem được nhật ký')}</td></tr>`;
      return;
    }
    actions = d.actions || {};
    $('scope').textContent = d.scope === 'all' ? '(mọi dự án)' : '(dự án bạn sở hữu)';
    if ($('fAction').options.length === 1) {
      for (const [k, v] of Object.entries(actions)) $('fAction').insertAdjacentHTML('beforeend', `<option value="${esc(k)}">${esc(v)}</option>`);
    }
    all = d.entries || [];
    if ($('fProject').options.length === 1) {
      const seen = new Map();
      for (const e of all) if (e.project_id && !seen.has(e.project_id)) seen.set(e.project_id, e.project || e.project_id);
      for (const [id, name] of seen) $('fProject').insertAdjacentHTML('beforeend', `<option value="${esc(id)}">${esc(name)}</option>`);
    }
    $('count').textContent = `${all.length} dòng`;
    $('rows').innerHTML = all.length ? all.map((e) => `<tr class="au-${esc((e.action || '').split('.')[0])}">
      <td class="mono">${esc(fmt(e.at))}</td>
      <td>${esc(e.user || '—')}${e.role ? ` <span class="muted">(${esc(e.role)})</span>` : ''}<div class="muted au-small">${esc(e.email || '')}</div></td>
      <td><span class="au-act ${/delete|purge|failed|reject|remove/.test(e.action) ? 'warn' : ''}">${esc(actions[e.action] || e.action)}</span></td>
      <td>${esc(e.project || e.project_id || '—')}</td>
      <td class="au-detail">${esc(detail(e))}</td>
      <td class="mono muted">${esc(e.ip || '')}</td></tr>`).join('')
      : '<tr><td colspan="6" class="au-empty">Chưa có hoạt động nào</td></tr>';
  }

  async function init() {
    await ALC.requireLogin();
    ALC.renderUser($('userBox'));
    ['fProject', 'fAction'].forEach((id) => $(id).addEventListener('change', load));
    let t = null;
    $('fUser').addEventListener('input', () => { clearTimeout(t); t = setTimeout(load, 300); });
    await load();
  }
  init();
})();
