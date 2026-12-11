from contextlib import asynccontextmanager
from sqlite3 import Error as SQLiteError
from typing import Literal
from pathlib import Path
from shutil import rmtree
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .auth import Auth
from .config import Settings
from .performance import PERIODS, PerformanceMonitor
from .preview import preview_routes
from .processing_progress import progress_path, read_processing_progress
from .run_log import read_entries, snapshot_path
from .sources import SourceUnavailable, Sources
from .store import DatabaseUnavailable, RunConflict, scoring_store

STATIC = Path(__file__).resolve().parent / 'static'
TEMPLATES = Path(__file__).resolve().parent / 'templates'
VERSION = (STATIC / 'version.txt').read_text(encoding='ascii').strip()


class StartRun(BaseModel):
    model_config = ConfigDict(extra='forbid')
    duration_seconds: int | None = Field(default=300, ge=1, le=86400, strict=True)


def create_app(settings=None, store=None):
    settings = settings or Settings.from_env()
    store = store or scoring_store(settings.connection)
    sources = Sources(settings)
    monitor = PerformanceMonitor(settings.data / '.performance.sqlite3')

    @asynccontextmanager
    async def lifespan(_):
        monitor.start()
        try:
            yield
        finally:
            monitor.stop()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan, version=VERSION)

    accounts = Auth(settings.connection)

    def json_only(request: Request):
        if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
            raise HTTPException(415, '请求须使用 application/json')

    auth = [Depends(accounts.require)]
    app.mount('/static', StaticFiles(directory=STATIC), name='static')
    app.include_router(accounts.routes())
    app.include_router(preview_routes(sources, json_only, accounts.recheck), dependencies=auth)

    @app.middleware('http')
    async def response_headers(request, call_next):
        request.state.correlation_id = str(uuid4())
        response = await call_next(request)
        response.headers['X-Request-ID'] = request.state.correlation_id
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
        path = request.url.path
        if path.startswith('/static/') and path.endswith(('.css', '.js')):
            response.headers['Cache-Control'] = 'no-cache'
        elif not path.startswith('/static/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(DatabaseUnavailable)
    def database_error(_, error):
        return JSONResponse({'detail': str(error)}, 503)

    @app.exception_handler(RunConflict)
    def active_run(_, error):
        return JSONResponse({'detail': '已有运行正在排队或计分'}, 409)

    @app.get('/login')
    def login_page():
        return FileResponse(TEMPLATES / 'login.html', media_type='text/html')

    @app.get('/')
    def index(request: Request):
        if not accounts.origin:
            return RedirectResponse('/login', status_code=303)
        try:
            user, _ = accounts.session(request)
        except HTTPException as error:
            if error.status_code == 401:
                return RedirectResponse('/login', status_code=303)
            raise
        if user.must_change:
            return RedirectResponse('/login', status_code=303)
        return FileResponse(TEMPLATES / 'index.html', media_type='text/html')

    @app.get('/api/performance/live', dependencies=auth)
    def performance_live(span: Literal['second', 'minute', 'hour'] = 'second'):
        try:
            return monitor.live(span)
        except (OSError, SQLiteError):
            raise HTTPException(503, '性能历史暂不可用') from None

    @app.get('/api/performance/history', dependencies=auth)
    def performance_history(span: Literal['minute', 'hour'] = 'minute',
                            page: int = Query(1, ge=1, le=24)):
        width, count = PERIODS[span]
        try:
            rows = monitor.history(width, count)
        except (OSError, SQLiteError):
            raise HTTPException(503, '性能历史暂不可用') from None
        if not any(any(row[key] is not None for key in ('cpu', 'gpu', 'memory', 'vram')) for row in rows):
            return {'rows': [], 'pages': 0}
        start = (page - 1) * 60
        return {'rows': rows[::-1][start:start + 60], 'pages': (count + 59) // 60}

    @app.get('/api/performance/algorithm', dependencies=auth)
    def algorithm_performance(page: int = Query(1, ge=1, le=1440), until: int | None = Query(None, ge=0)):
        try:
            return monitor.algorithm_history(page, until)
        except (OSError, SQLiteError):
            raise HTTPException(503, '算法性能记录暂不可用') from None

    @app.get('/api/status', dependencies=auth)
    def overview():
        source_message = None
        try:
            sources.scoring_input()
        except SourceUnavailable as error:
            source_message = str(error)
        runs = store.runs()
        current = next((run for run in runs if run['status'] in {'queued', 'running', 'stopping'}),
                       runs[0] if runs else None)
        processing = read_processing_progress(progress_path(settings.data, current['id'])) if current else None
        return {
            'source_name': settings.source_name,
            'source_kind': 'replay' if settings.replay else 'rtsp',
            'source_ready': source_message is None,
            'source_message': source_message,
            'runs': runs,
            'processing_progress': processing,
        }

    @app.post('/api/runs', status_code=202, dependencies=auth + [Depends(json_only)])
    def start(payload: StartRun):
        try:
            sources.scoring_input()
        except SourceUnavailable as error:
            raise HTTPException(503, str(error)) from None
        return {'id': store.create(settings.source_name, payload.duration_seconds)}

    @app.post('/api/runs/{run_id}/stop', dependencies=auth + [Depends(json_only)])
    def stop(run_id: UUID):
        if not store.stop(str(run_id)):
            if store.run(str(run_id)) is None:
                raise HTTPException(404, '运行不存在')
            raise HTTPException(409, '运行已结束')
        return {'accepted': True}

    @app.get('/api/history', dependencies=auth)
    def history(offset: int = Query(0, ge=0, le=2147483597)):
        return store.history(offset)

    @app.delete('/api/history/{run_id}', status_code=204, dependencies=auth)
    def delete_history(run_id: UUID):
        key = str(run_id)

        def remove_files():
            directory = settings.run_dir(key)
            try:
                directory.lstat()
            except FileNotFoundError:
                pass
            else:
                rmtree(directory)
            for path in (snapshot_path(settings.data, key), progress_path(settings.data, key)):
                path.unlink(missing_ok=True)
                path.with_suffix('.tmp').unlink(missing_ok=True)

        try:
            result = store.delete_history(key, remove_files)
        except OSError:
            raise HTTPException(503, '有文件未能删除，请关闭相关视频或 Excel 后重试') from None
        if result == 'missing':
            raise HTTPException(404, '历史运行不存在')
        if result == 'active':
            raise HTTPException(409, '运行结束后才能删除')
        return Response(status_code=204)

    @app.get('/api/history/{run_id}/logs', dependencies=auth)
    def history_logs(run_id: UUID):
        key = str(run_id)
        run = store.run(key)
        if run is None:
            raise HTTPException(404, '历史运行不存在')
        if run['status'] in {'queued', 'running', 'stopping'}:
            raise HTTPException(409, '运行结束后才能查看归档日志')
        entries, _ = read_entries(snapshot_path(settings.data, key), 0)
        return {'entries': entries}

    @app.get('/api/runs/{run_id}/landings', dependencies=auth)
    def landings(run_id: UUID, before: int = Query(2147483647, ge=1, le=2147483647)):
        key = str(run_id)
        run = store.run(key)
        if run is None:
            raise HTTPException(404, '运行不存在')
        return dict(store.landings(key, before), run=run, workbook=(settings.run_dir(key) / '成绩.xlsx').is_file())

    @app.get('/api/runs/{run_id}/logs', dependencies=auth)
    def logs(run_id: UUID, after: int = Query(0, ge=0)):
        key = str(run_id)
        run = store.run(key)
        if run is None:
            raise HTTPException(404, '运行不存在')
        active = run['status'] in {'queued', 'running', 'stopping'}
        entries, reset = read_entries(snapshot_path(settings.data, key), after) if active else ([], False)
        return {'active': active, 'entries': entries, 'reset': reset,
                'next_after': entries[-1]['sequence'] if entries else after}

    @app.get('/api/runs/{run_id}/landings/{sequence}/video', dependencies=auth)
    def video(run_id: UUID, sequence: int):
        if not 1 <= sequence < 2147483647 or not store.landing(str(run_id), sequence):
            raise HTTPException(404, '成绩不存在')
        path = settings.run_dir(run_id) / 'browser' / f'{sequence:05d}.mp4'
        if not path.is_file():
            raise HTTPException(404, '回放文件不可用')
        return FileResponse(path, media_type='video/mp4')

    @app.get('/api/runs/{run_id}/workbook', dependencies=auth)
    def workbook(run_id: UUID):
        run = store.run(str(run_id))
        path = settings.run_dir(run_id) / '成绩.xlsx'
        if run is None or not path.is_file():
            raise HTTPException(404, '成绩表不可用')
        if run['status'] in {'queued', 'running', 'stopping'}:
            raise HTTPException(409, '运行结束后可下载成绩表')
        return FileResponse(path, filename='成绩.xlsx')

    return app


app = create_app()
