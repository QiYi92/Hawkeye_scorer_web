"""Browser authentication and same-origin request validation."""
import asyncio
from contextlib import contextmanager
import hmac
import ipaddress
import json
import os
import re
import secrets
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from argon2.low_level import Type
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from .auth_store import auth_store

NAME = re.compile(r'[A-Za-z0-9_.-]{3,32}')
TOKEN = re.compile(r'[A-Za-z0-9_-]{43}')
HASHER = PasswordHasher(memory_cost=19 * 1024, time_cost=2, parallelism=1, type=Type.ID)
HASH_SLOTS = BoundedSemaphore(4)
DUMMY_HASH = HASHER.hash(secrets.token_urlsafe(32))


def valid_password(password):
    return (isinstance(password, str) and 9 <= len(password) <= 128
            and bool(re.search(r'[A-Za-z]', password)) and bool(re.search(r'[0-9]', password)))


def verifies(password_hash, password):
    try:
        return HASHER.verify(password_hash, password)
    except (VerificationError, ValueError):
        return False


@contextmanager
def hash_capacity():
    if not HASH_SLOTS.acquire(blocking=False):
        raise HTTPException(503, '认证服务繁忙，请稍后重试', headers={'Retry-After': '2'})
    try:
        yield
    finally:
        HASH_SLOTS.release()


async def credentials_json(request, fields):
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, '请求须使用 application/json')
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 4096:
            raise HTTPException(413, '登录请求过大')
        data.extend(chunk)
    try:
        parsed = json.loads(data)
        if isinstance(parsed, dict) and set(parsed) == set(fields):
            values = tuple(parsed[key] for key in fields)
            if all(isinstance(value, str) and len(value) <= 128
                   and len(value.encode('utf-8')) <= 512 for value in values):
                return values
    except (ValueError, RecursionError):
        pass
    raise HTTPException(400, '请求格式有误')


def loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Auth:
    def __init__(self, connection):
        self.store = auth_store(connection)
        self.local = os.getenv('HAWKEYE_INSECURE_LOCAL_AUTH') == '1'
        self.origin = os.getenv('HAWKEYE_PUBLIC_ORIGIN', 'http://127.0.0.1:8016' if self.local else '')
        configured_key = os.getenv('HAWKEYE_AUTH_CSRF_KEY', '')
        self.csrf_key = configured_key.encode() if configured_key else secrets.token_bytes(32)
        self.cookie = 'hawkeye-local' if self.local else '__Host-hawkeye'
        if self.origin:
            origin = urlsplit(self.origin)
            expected_scheme = 'http' if self.local else 'https'
            if (origin.scheme != expected_scheme or origin.path or origin.query or origin.fragment
                    or not origin.hostname or origin.username is not None
                    or (self.local and not loopback(origin.hostname))):
                raise ValueError('HAWKEYE_PUBLIC_ORIGIN 须设置为站点源地址，不含路径')
            if not self.local and len(configured_key.encode()) < 32:
                raise ValueError('HAWKEYE_AUTH_CSRF_KEY 至少需要 32 字节')

    def check_transport(self, request):
        if not self.origin:
            raise HTTPException(503, '站点登录尚未配置')
        if self.local:
            expected = urlsplit(self.origin)
            if (not request.client or not loopback(request.client.host)
                    or request.url.scheme != 'http' or request.url.netloc != expected.netloc):
                raise HTTPException(403, '本地调试登录仅允许从回环地址访问')
        elif request.url.scheme != 'https':
            raise HTTPException(403, '请通过 HTTPS 使用登录系统')

    def check_origin(self, request):
        self.check_transport(request)
        if request.headers.getlist('origin') != [self.origin]:
            raise HTTPException(403, '请求来源无效')

    def csrf(self, token):
        return hmac.digest(self.csrf_key, token.encode('ascii'), 'sha256').hex()

    def session(self, request: Request):
        self.check_transport(request)
        token = request.cookies.get(self.cookie, '')
        if not TOKEN.fullmatch(token) or not (user := self.store.session(token)):
            raise HTTPException(401, '请登录鹰眼计分台')
        return user, token

    def check_csrf(self, request, token):
        self.check_origin(request)
        value = request.headers.get('x-csrf-token', '')
        if not re.fullmatch(r'[a-f0-9]{64}', value) or not hmac.compare_digest(value, self.csrf(token)):
            raise HTTPException(403, '请求验证失败，请刷新后重试')

    def require(self, request: Request):
        user, token = self.session(request)
        if user.must_change:
            raise HTTPException(403, '请先修改临时密码',
                                headers={'X-Hawkeye-Auth': 'password-change-required'})
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            self.check_csrf(request, token)
        return user

    def recheck(self, request):
        user, _ = self.session(request)
        if user.must_change:
            raise HTTPException(403, '请先修改临时密码')

    def set_cookie(self, response, token):
        response.set_cookie(self.cookie, token, max_age=8 * 3600, path='/', httponly=True,
                            secure=not self.local, samesite='strict')

    def expire_cookie(self):
        response = Response(status_code=204)
        response.delete_cookie(self.cookie, path='/', httponly=True, secure=not self.local, samesite='strict')
        return response

    def reserve(self, request, name):
        try:
            ip = str(ipaddress.ip_address(request.client.host)) if request.client else 'unknown'
        except ValueError:
            ip = 'unknown'
        bucket, retry = self.store.reserve_login(name, ip, request.state.correlation_id)
        if retry:
            raise HTTPException(429, '尝试次数过多，请稍后重试', headers={'Retry-After': str(retry)})
        return bucket

    def sign_in(self, request, username, password):
        name = username.lower() if NAME.fullmatch(username) else ''
        bucket = self.reserve(request, name)
        account = self.store.credentials(name) if name else None
        with hash_capacity():
            correct = verifies(account.password_hash if account else DUMMY_HASH, password)
        if not account or not correct:
            self.store.record_failure(name, 'login', request.state.correlation_id)
            raise HTTPException(401, '账号或密码错误')
        token = secrets.token_urlsafe(32)
        previous = request.cookies.get(self.cookie, '')
        if not self.store.issue(account, name, bucket, token,
                                previous if TOKEN.fullmatch(previous) else None, request.state.correlation_id):
            raise HTTPException(401, '账号或密码错误')
        return token

    def update_password(self, request, user, token, current, replacement):
        if not valid_password(replacement):
            raise HTTPException(400, '新密码须为 9–128 个字符，且至少包含一个英文字母和一个数字')
        bucket = self.reserve(request, user.name_key)
        account = self.store.password_record(user.id)
        with hash_capacity():
            correct = account and verifies(account.password_hash, current)
            password_hash = HASHER.hash(replacement) if correct and current != replacement else None
        if not correct:
            self.store.record_failure(user.name_key, 'password_change', request.state.correlation_id)
            raise HTTPException(400, '当前密码错误')
        if not password_hash:
            raise HTTPException(400, '新密码须与当前密码不同')
        if not self.store.change_password(account, token, password_hash, bucket, request.state.correlation_id):
            raise HTTPException(401, '会话已失效，请重新登录')

    def routes(self):
        router = APIRouter(prefix='/api/auth')

        @router.post('/login', status_code=204)
        async def login(request: Request):
            self.check_origin(request)
            username, password = await credentials_json(request, ('username', 'password'))
            token = await asyncio.to_thread(self.sign_in, request, username, password)
            response = Response(status_code=204)
            self.set_cookie(response, token)
            return response

        @router.get('/me')
        def me(session=Depends(self.session)):
            user, token = session
            return {'username': user.username, 'avatarKey': user.avatar_key, 'role': user.role,
                    'mustChangePassword': bool(user.must_change), 'csrfToken': self.csrf(token)}

        @router.post('/activity', status_code=204, dependencies=[Depends(self.require)])
        def activity(session=Depends(self.session)):
            self.store.activity(session[1])
            return Response(status_code=204)

        @router.post('/logout', status_code=204)
        def logout(request: Request, session=Depends(self.session)):
            user, token = session
            self.check_csrf(request, token)
            self.store.logout(token, user.name_key, request.state.correlation_id)
            return self.expire_cookie()

        @router.post('/password', status_code=204)
        async def password(request: Request, session=Depends(self.session)):
            user, token = session
            self.check_csrf(request, token)
            current, replacement = await credentials_json(request, ('currentPassword', 'newPassword'))
            await asyncio.to_thread(self.update_password, request, user, token, current, replacement)
            return self.expire_cookie()

        return router
