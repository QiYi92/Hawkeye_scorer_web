"""Same-origin RTSP preview for the operator dashboard."""
import asyncio
from contextlib import aclosing
import json
import shutil

from anyio import CancelScope
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from .sources import SourceNotAllowed, SourceUnavailable
from .store import DatabaseUnavailable


MAX_FRAME = 2 * 1024 * 1024
FRAME_TIMEOUT = 10
MAX_STREAMS = 4


async def read_address(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 16_384:
            raise HTTPException(413, '视频流地址过长')
        body.extend(chunk)
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise HTTPException(400, '请输入有效的 RTSP 地址') from None
    if not isinstance(data, dict) or not isinstance(data.get('url'), str):
        raise HTTPException(400, '请输入有效的 RTSP 地址')
    return data['url'].strip()


async def read_frame(pipe):
    boundary = await pipe.readline()
    if boundary == b'\r\n':
        boundary = await pipe.readline()
    if boundary != b'--ffmpeg\r\n':
        raise ValueError
    content_type = await pipe.readline()
    length = await pipe.readline()
    if content_type != b'Content-type: image/jpeg\r\n' or not length.startswith(b'Content-length: '):
        raise ValueError
    size = int(length.removeprefix(b'Content-length: '))
    if not 0 < size <= MAX_FRAME or await pipe.readline() != b'\r\n':
        raise ValueError
    return await pipe.readexactly(size)


async def close_process(process):
    with CancelScope(shield=True):
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.communicate(), timeout=2)
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.communicate()


class PreviewResponse(StreamingResponse):
    async def stream_response(self, send):
        async with aclosing(self.body_iterator):
            await super().stream_response(send)


def preview_routes(sources, json_only, validate_session):
    router = APIRouter(prefix='/api/preview')

    def check_address(url):
        try:
            sources.validate_rtsp(url)
        except SourceNotAllowed:
            raise HTTPException(403, '此机位未配置为允许预览') from None
        except ValueError:
            raise HTTPException(400, '请输入有效的 RTSP 地址') from None

    @router.get('/source')
    def source():
        try:
            return {'url': sources.rtsp_url()}
        except SourceUnavailable as error:
            raise HTTPException(503, str(error)) from None

    @router.put('/source', dependencies=[Depends(json_only)])
    async def save(request: Request):
        url = await read_address(request)
        check_address(url)
        try:
            await asyncio.to_thread(sources.save_rtsp, url)
        except OSError:
            raise HTTPException(503, '暂时无法保存预览地址') from None
        return {'url': url}

    active_streams = 0

    @router.post('/stream', dependencies=[Depends(json_only)])
    async def stream(request: Request):
        url = await read_address(request)
        check_address(url)
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise HTTPException(503, '服务器未安装 FFmpeg')
        if active_streams >= MAX_STREAMS:
            raise HTTPException(429, '预览连接数已达上限，请稍后重试')

        async def frames():
            nonlocal active_streams
            # Recheck at iteration time so a response that never starts uses no slot.
            if active_streams >= MAX_STREAMS:
                yield b'\x00\x00\x00\x00'
                return
            active_streams += 1
            process = None
            watcher = frame_read = None

            async def watch_session():
                try:
                    while True:
                        await asyncio.sleep(5)
                        await asyncio.to_thread(validate_session, request)
                except (HTTPException, DatabaseUnavailable):
                    return

            try:
                with CancelScope(shield=True):
                    process = await asyncio.create_subprocess_exec(
                        ffmpeg, '-nostdin', '-loglevel', 'error',
                        '-f', 'rtsp', '-rtsp_transport', 'tcp', '-protocol_whitelist', 'tcp,rtp',
                        '-allowed_media_types', 'video',
                        '-timeout', str(FRAME_TIMEOUT * 1_000_000), '-i', url,
                        '-map', '0:v:0', '-an', '-vf', "fps=10,scale='min(960,iw)':-2",
                        '-c:v', 'mjpeg', '-q:v', '5', '-threads', '1',
                        '-flush_packets', '1', '-f', 'mpjpeg', 'pipe:1',
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                    )
                watcher = asyncio.create_task(watch_session())
                while True:
                    frame_read = asyncio.create_task(asyncio.wait_for(read_frame(process.stdout), FRAME_TIMEOUT))
                    done, _ = await asyncio.wait((watcher, frame_read), return_when=asyncio.FIRST_COMPLETED)
                    if watcher in done:
                        break
                    frame = frame_read.result()
                    yield len(frame).to_bytes(4, 'big') + frame
            except TimeoutError:
                yield b'\x00\x00\x00\x01'
            except (OSError, ValueError, asyncio.IncompleteReadError, NotImplementedError):
                return
            finally:
                try:
                    with CancelScope(shield=True):
                        tasks = [task for task in (watcher, frame_read) if task is not None]
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        if process is not None:
                            await close_process(process)
                finally:
                    active_streams -= 1

        return PreviewResponse(frames(), media_type='application/octet-stream')

    return router
