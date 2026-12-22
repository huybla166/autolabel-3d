/* AutoLabel — phần dùng chung cho mọi trang: đăng nhập, người dùng trên thanh trên, màn "dự án không còn". */
'use strict';

window.ALC = (() => {
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  let mePromise = null;

  // GET /api/v1/auth/me một lần cho cả trang
  function me() {
    if (!mePromise) mePromise = fetch('/api/v1/auth/me').then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    return mePromise;
  }

  // Trang login kèm ?next=<trang hiện tại> để đăng nhập xong quay lại đúng chỗ
  function loginUrl() {
    return `/ui/login.html?next=${encodeURIComponent(location.pathname + location.search)}`;
  }

  // Máy chủ bắt đăng nhập mà chưa đăng nhập: chuyển sang trang login. Trả về {user, auth_required, ...}
  async function requireLogin() {
    const m = await me();
    if (m.auth_required && !m.user) {
      location.replace(loginUrl());
      return new Promise(() => {}); // dừng mọi việc phía sau trong lúc chuyển trang
    }
    return m;
  }

  // Tên người dùng + nút Đăng xuất (hoặc link Đăng nhập) vào phần tử el
  async function renderUser(el) {
    if (!el) return;
    const m = await me();
    const u = m.user;
    el.innerHTML = u
      ? `<i class="ri-user-line avatar-icon"></i><span class="user-name" title="${esc(u.email)}">${esc(u.name)}${u.admin ? ' (admin)' : ''}</span>
         <button class="btn-action al-logout" type="button">Đăng xuất</button>`
      : `<i class="ri-user-line avatar-icon"></i><a class="user-name" href="${esc(loginUrl())}">Đăng nhập</a>`;
    el.removeAttribute('onclick');
    el.querySelector('.al-logout')?.addEventListener('click', async () => {
      await fetch('/api/v1/auth/logout', { method: 'POST' }).catch(() => {});
      location.href = '/ui/login.html';
    });
  }

  // Dự án đã bị xoá / không còn quyền: thay cả trang bằng một thông báo + nút về danh sách
  function showGone(code) {
    const forbidden = code === 'NOT_MEMBER' || code === 'FORBIDDEN';
    const title = forbidden ? 'Bạn không còn là thành viên dự án' : 'Dự án đã bị xoá';
    const sub = forbidden ? 'Nhờ chủ dự án mời lại nếu cần truy cập.' : 'Nếu xoá nhầm, chủ dự án có thể khôi phục trong Thùng rác trong vòng 7 ngày.';
    document.title = `${title} — AutoLabel`;
    document.body.className = 'al-gone-page';
    document.body.innerHTML = `<div class="al-gone"><div class="al-gone-card">
      <div class="al-gone-icon">⌫</div><h1>${esc(title)}</h1><p>${esc(sub)}</p>
      <a class="al-gone-btn" href="/ui/projects.html">Về danh sách dự án</a></div></div>`;
    if (!document.getElementById('al-gone-style')) {
      const st = document.createElement('style');
      st.id = 'al-gone-style';
      st.textContent = `body.al-gone-page{margin:0;background:#f5f7fa;font-family:Inter,system-ui,sans-serif;color:#1f2937}
        .al-gone{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:16px}
        .al-gone-card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:32px 28px;max-width:440px;text-align:center;box-shadow:0 4px 16px rgba(0,0,0,.06)}
        .al-gone-icon{font-size:30px;color:#9ca3af}.al-gone h1{font-size:20px;margin:10px 0 8px}.al-gone p{font-size:14px;color:#6b7280;line-height:1.5;margin:0 0 20px}
        .al-gone-btn{display:inline-block;background:#1677ff;color:#fff;text-decoration:none;padding:9px 18px;border-radius:6px;font-size:14px;font-weight:500}`;
      document.head.appendChild(st);
    }
  }

  // Lỗi API của một dự án đã mất (404 PROJECT_NOT_FOUND / 403 NOT_MEMBER): hiện màn "dự án không còn", trả true
  function goneIfMissing(code) {
    if (code === 'PROJECT_NOT_FOUND' || code === 'NOT_MEMBER') {
      showGone(code);
      return true;
    }
    return false;
  }

  // Tab duyệt theo loại dữ liệu của dự án: video -> Video; ảnh rời -> Ảnh; có LiDAR (nuScenes, KITTI,
  // LiDAR + camera) -> 3D + 2D (ảnh camera). Chưa có kết quả 3D (thiếu môi trường 3D) thì chỉ 2D.
  function projectModes(p) {
    if (!p) return ['image', 'video', '3d'];
    const has3d = (p.steps || []).some((s) => s.name === 'predict3d' && s.status === 'done');
    if (p.stats?.has_lidar) {
      return has3d ? ['3d', 'image'] : ['image'];
    }
    if (p.kind === 'video' || (p.kind === 'images' && p.options?.sequential)) return ['video'];
    if (p.kind === 'images') return ['image'];
    return ['image', 'video'];
  }
  window.projectModes = projectModes;

  // Link "Nhật ký" trên thanh trên: chỉ admin và owner dự án (API trả 403 cho người khác)
  async function showAuditLink() {
    const a = document.getElementById('navAudit');
    if (!a) return;
    const r = await fetch('/api/v1/audit?limit=1').catch(() => null);
    a.classList.toggle('hidden', !r?.ok);
  }

  // Quản lý chế độ Sáng / Tối (Dark / Light mode)
  function getTheme() {
    return localStorage.getItem('autolabel_theme') || (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  }

  function setTheme(t) {
    const theme = t === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem('autolabel_theme', theme); } catch (e) {}
    updateThemeToggles();
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute('data-theme') || getTheme();
    const next = cur === 'dark' ? 'light' : 'dark';
    setTheme(next);
  }

  function ensureThemeToggleInHeader() {
    // Tìm header hoặc topbar
    const header = document.querySelector('.header, .topbar, .flow-stepper-bar');
    if (!header) {
      // Nếu là trang login hoặc trang không có header chuẩn, gắn ở góc phải màn hình
      if (!document.querySelector('.theme-toggle-btn')) {
        const floatBox = document.createElement('div');
        floatBox.style.cssText = 'position:fixed;top:14px;right:16px;z-index:9999;';
        floatBox.innerHTML = '<button class="theme-toggle-btn" type="button"></button>';
        document.body.appendChild(floatBox);
      }
      return;
    }

    if (header.querySelector('.theme-toggle-btn')) return;

    const btn = document.createElement('button');
    btn.className = 'theme-toggle-btn';
    btn.type = 'button';

    const rightContainer = header.querySelector('.header-right, .topbar-right, [style*="margin-left: auto"]');
    if (rightContainer) {
      rightContainer.prepend(btn);
    } else {
      header.appendChild(btn);
    }
  }

  function updateThemeToggles() {
    ensureThemeToggleInHeader();
    const cur = document.documentElement.getAttribute('data-theme') || 'light';
    const isDark = cur === 'dark';
    document.querySelectorAll('.theme-toggle-btn').forEach((btn) => {
      btn.setAttribute('aria-label', isDark ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối');
      btn.setAttribute('title', isDark ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối');
      btn.innerHTML = `
        <span class="theme-switch-wrap" title="${isDark ? 'Chuyển sang chế độ sáng' : 'Chuyển sang chế độ tối'}">
          <span style="font-size: 12px; font-weight: 500; display: inline-flex; align-items: center; gap: 4px;">
            <i class="${isDark ? 'ri-moon-line' : 'ri-sun-line'}" style="color: ${isDark ? '#60a5fa' : '#f59e0b'};"></i>
            <span>${isDark ? 'Tối' : 'Sáng'}</span>
          </span>
          <span class="theme-switch" role="switch" aria-checked="${isDark}">
            <span class="theme-switch-thumb">
              <i class="${isDark ? 'ri-moon-fill' : 'ri-sun-fill'}" style="font-size: 11px;"></i>
            </span>
          </span>
        </span>
      `;
      if (!btn._themeBound) {
        btn._themeBound = true;
        btn.addEventListener('click', (e) => {
          e.preventDefault();
          e.stopPropagation();
          toggleTheme();
        });
      }
    });
  }

  function initTheme() {
    const t = getTheme();
    document.documentElement.setAttribute('data-theme', t);
    updateThemeToggles();
  }

  // Khởi tạo ngay và lắng nghe cả DOMContentLoaded
  initTheme();
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
      showAuditLink();
      initTheme();
    });
  } else {
    showAuditLink();
    initTheme();
  }

  // Global helper để có thể gọi trực tiếp từ console hoặc onclick="toggleTheme()"
  window.toggleTheme = toggleTheme;

  return { esc, me, loginUrl, requireLogin, renderUser, showGone, goneIfMissing, showAuditLink, projectModes, getTheme, setTheme, toggleTheme, initTheme };
})();
