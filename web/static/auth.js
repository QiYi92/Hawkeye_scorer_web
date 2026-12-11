/* Shared browser session transport. The session cookie stays HttpOnly. */
(() => {
  let profile;
  const version = document.getElementById('account-version');
  if (version) {
    fetch('/static/version.txt', {cache: 'no-cache'}).then(async (response) => {
      if (!response.ok) return;
      const label = (await response.text()).trim();
      if (/^ver\d+\.\d+\.\d+$/.test(label)) {
        version.textContent = label;
        version.hidden = false;
      }
    }).catch(() => {});
  }
  const goToLogin = () => location.replace('/login');

  async function me() {
    profile ??= fetch('/api/auth/me', {cache: 'no-store'}).then(async (response) => {
      if (response.status === 401) return null;
      if (!response.ok) throw new Error('暂时无法检查登录状态');
      return response.json();
    }).catch((error) => {
      profile = undefined;
      throw error;
    });
    return profile;
  }

  async function request(path, options = {}) {
    const headers = new Headers(options.headers);
    if (options.method && options.method !== 'GET' && path !== '/api/auth/login') {
      const user = await me();
      if (!user) {
        goToLogin();
        throw new Error('会话已失效');
      }
      headers.set('X-CSRF-Token', user.csrfToken);
    }
    const response = await fetch(path, {...options, headers});
    if (path !== '/api/auth/login' && (response.status === 401 ||
        response.headers.get('X-Hawkeye-Auth') === 'password-change-required')) {
      profile = undefined;
      goToLogin();
    }
    return response;
  }

  async function submit(path, fields) {
    const response = await request(path, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(fields),
    });
    if (!response.ok) {
      const {detail} = await response.json().catch(() => ({}));
      throw new Error(typeof detail === 'string' ? detail : '请求失败，请稍后重试');
    }
    profile = undefined;
  }

  function connectForm(form, path, message, success) {
    if (!form) return;
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const button = form.querySelector('button[type="submit"]');
      if (button.disabled) return;
      button.disabled = true;
      message.textContent = '';
      try {
        await submit(path, Object.fromEntries(new FormData(form)));
        form.reset();
        await success();
      } catch (error) {
        message.textContent = error.message;
      } finally {
        button.disabled = false;
      }
    });
  }

  function addPasswordToggle(input) {
    const field = document.createElement('div');
    field.className = 'password-field';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'password-visibility';
    button.setAttribute('aria-controls', input.id);
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/>
      <circle cx="12" cy="12" r="2.5"/>
      <path class="password-eye-slash" d="m4 4 16 16"/>
    </svg>`;
    const label = input.labels[0]?.textContent.trim() || '密码';
    const show = (visible) => {
      input.type = visible ? 'text' : 'password';
      button.dataset.visible = String(visible);
      button.setAttribute('aria-label', (visible ? '隐藏' : '显示') + label);
    };
    input.spellcheck = false;
    input.setAttribute('autocapitalize', 'off');
    input.setAttribute('autocorrect', 'off');
    input.before(field);
    field.append(input, button);
    show(false);
    button.addEventListener('click', () => show(input.type === 'password'));
    input.form.addEventListener('reset', () => show(false));
  }

  document.querySelectorAll('input[type="password"]').forEach(addPasswordToggle);

  window.HawkeyeAuth = {request};
  const get = (id) => document.getElementById(id);
  const loginForm = get('login-form');
  const passwordForm = get('password-form');
  const menu = get('account-menu');

  connectForm(passwordForm, '/api/auth/password', get('password-message'), () => {
    location.replace('/login?password=changed');
  });

  if (loginForm) {
    const loginMessage = get('login-message');
    const passwordView = get('password-view');
    const intro = get('login-view');
    const show = async () => {
      try {
        const user = await me();
        if (user?.mustChangePassword) {
          intro.hidden = true;
          passwordView.hidden = false;
          get('current-password').focus();
        } else if (user) {
          location.replace('/');
        }
      } catch (error) {
        loginMessage.textContent = error.message;
      }
    };
    if (new URLSearchParams(location.search).get('password') === 'changed') {
      loginMessage.textContent = '密码已修改，请使用新密码登录。';
    }
    connectForm(loginForm, '/api/auth/login', loginMessage, show);
    get('forced-logout').addEventListener('click', async () => {
      try {
        await submit('/api/auth/logout', {});
        goToLogin();
      } catch (error) {
        get('password-message').textContent = error.message;
      }
    });
    show();
  }

  if (menu) {
    const summary = menu.querySelector('summary');
    const dialog = get('password-dialog');
    const message = get('account-message');
    const closeMenu = () => {
      menu.open = false;
      summary.focus();
    };
    me().then((user) => {
      if (!user || user.mustChangePassword) return goToLogin();
      get('account-name').textContent = user.username;
      get('account-avatar').textContent = user.username[0].toUpperCase();
      summary.setAttribute('aria-label', user.username + '，账号操作');
      menu.hidden = false;
    }).catch((error) => {
      message.textContent = error.message;
    });
    document.addEventListener('click', (event) => {
      if (menu.open && !menu.contains(event.target)) menu.open = false;
    });
    document.addEventListener('keydown', (event) => {
      if (menu.open && event.key === 'Escape') {
        event.preventDefault();
        closeMenu();
      }
    });
    get('open-password').addEventListener('click', () => {
      closeMenu();
      get('password-message').textContent = '';
      dialog.showModal();
    });
    get('cancel-password').addEventListener('click', () => dialog.close());
    dialog.addEventListener('close', () => {
      passwordForm.reset();
      summary.focus();
    });
    get('account-logout').addEventListener('click', async (event) => {
      event.currentTarget.disabled = true;
      try {
        await submit('/api/auth/logout', {});
        goToLogin();
      } catch (error) {
        get('account-action-message').textContent = error.message;
        get('account-logout').disabled = false;
      }
    });

    let lastActivity = Date.now();
    function activity(event) {
      if (!event.isTrusted || document.hidden || Date.now() - lastActivity < 60000) return;
      lastActivity = Date.now();
      request('/api/auth/activity', {method: 'POST'}).catch(() => {});
    }
    for (const event of ['pointerdown', 'keydown', 'wheel']) {
      document.addEventListener(event, activity, {passive: true});
    }
  }
})();
