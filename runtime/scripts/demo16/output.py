"""Publish a matching video and workbook row for each confirmed landing."""
import logging
from statistics import median
from time import sleep

import cv2

from demo13.display_text import draw_label
from demo15.render import annotate
from demo15.target_plan import contact_plan_point, project_point, ring_score

from .analysis import AFTER, BEFORE
from .progress import frame_progress
from .stream import read_images

LOG = logging.getLogger('demo16')


class Results:
    def __init__(self, output, profile=None):
        try:
            from openpyxl import Workbook
        except ImportError as error:
            raise RuntimeError('缺少 Excel 依赖，请安装 requirements-demo16.txt') from error
        self.output = output
        self.profile = profile
        self.on_recorded = None
        self.workbook = Workbook()
        self.sheet = self.workbook.active
        self.sheet.title = '降落成绩'
        self.sheet.append(['运动员 ID', '触地时间（秒）', '分数', '成绩状态', '标记视频'])
        self.sheet.freeze_panes = 'A2'
        for col, width in zip('ABCDE', (16, 22, 12, 16, 25)):
            self.sheet.column_dimensions[col].width = width
        self._save()

    def _save(self):
        temporary = self.output/'.成绩.tmp.xlsx'
        try:
            self.workbook.save(temporary)
            for attempt in range(10):
                try:
                    temporary.replace(self.output/'成绩.xlsx')
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    sleep(.1)
        finally:
            temporary.unlink(missing_ok=True)

    def publish(self, landing):
        result = landing.result
        contact = landing.frames[result['event']['frame_id']].time
        athlete_id = f'#{self.sheet.max_row:05d}'
        path = self.output/f'{athlete_id}.mp4'
        point, score, status = landing_score(landing)
        temporary = self.output/f'.{athlete_id}.tmp.mp4'
        if self.profile is None:
            encode_clip(temporary, landing, athlete_id, contact, point)
        else:
            with self.profile.stage('video_export'):
                encode_clip(temporary, landing, athlete_id, contact, point)
        temporary.replace(path)
        try:
            self.sheet.append([athlete_id, round(contact, 3), score, status, path.name])
            self._save()
        except Exception:
            self.sheet.delete_rows(self.sheet.max_row)
            path.unlink(missing_ok=True)
            raise
        if callback := self.on_recorded:
            callback(self.sheet.max_row - 1)
        if self.profile is not None:
            event = result['event']
            selected = clip_indices(landing, contact)
            self.profile.published(dict(
                athlete_id=athlete_id, candidate_id=landing.candidate_id,
                contact=frame_signature(landing.frames[event['frame_id']]),
                confirmation=frame_signature(landing.frames[event.get('confirmation_frame', event['frame_id'])]),
                point_px=event['point_px'], target_hit=result['target_hit'], score=score, score_status=status,
                point_precision=result['point_precision'], target_region=event.get('target_region'),
                clip_first=frame_signature(landing.frames[selected[0]]),
                clip_last=frame_signature(landing.frames[selected[-1]]), clip_frames=len(selected)))
        LOG.info('%s，触地 %.3f 秒，落点 %s，成绩 %s%s', athlete_id, contact, result['event']['point_px'],
                 '' if score is None else f'{score} 分，', status, extra={'terminal_message': True})


def landing_score(landing):
    result = landing.result
    point = contact_plan_point(landing.rows, result)
    score = ring_score(point, result['target_hit'], result['point_precision'])
    if landing.clip_start is None:
        return point, score, '待确认' if score is None else '已计分'
    if score is not None and result['status'] == 'confirmed_estimate' and result['point_precision'] == 'refined':
        return point, score, '已计分'
    event = result['event']
    if point is None and event['point_px'] is not None:
        model = landing.rows[event['frame_id']]['target'].get('ring_model', {})
        point = project_point(event['point_px'], model)
    if score is None:
        score = ring_score(point, 'hit')
    return point, score, '待复核'


def frame_signature(frame):
    return dict(segment=f'{frame.path.parent.name}/{frame.path.name}', index=frame.index, time=frame.time)


def clip_indices(landing, contact):
    start = clip_start(landing, contact)
    end = contact + AFTER
    return [i for i, frame in enumerate(landing.frames) if start <= frame.time <= end + 1e-8]


def clip_start(landing, contact):
    return landing.clip_start if landing.clip_start is not None else min(contact - BEFORE, landing.approach_start)


def encode_clip(path, landing, athlete_id, contact, point):
    start = clip_start(landing, contact)
    end = contact + AFTER
    indices = clip_indices(landing, contact)
    frames = [landing.frames[i] for i in indices]
    if frames[0].time > start + 1 / frames[0].fps + 1e-6 or frames[-1].time + 1 / frames[-1].fps < end - 1e-6:
        LOG.info('%s 视频片段截短，收到的画面范围 %.3f–%.3f 秒', athlete_id, frames[0].time, frames[-1].time,
                     extra={'terminal_message': True})
    fps = median(frame.fps for frame in frames)
    trace = [min((foot['depth_residual'] for foot in row['feet'] if foot.get('depth_residual') is not None),
                 default=None) for row in landing.rows]
    _, score, status = landing_score(landing) if landing.clip_start is not None else (None, None, None)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, frames[0].size)
    try:
        if not writer.isOpened():
            raise RuntimeError(f'无法创建标记视频：{path}')
        with frame_progress('标记视频导出进度', {athlete_id: len(frames)}) as bars:
            for index, image in zip(indices, read_images(frames), strict=True):
                row = landing.rows[index]
                result = landing.result
                event = result['event']
                if status is None:
                    canvas = annotate(image, row, result, trace=trace,
                                      view_title=f'Demo16 {athlete_id}', plan_point=point)
                else:
                    canvas = render_pose_landing(image, row, result, event, trace, athlete_id, point, score, status)
                writer.write(canvas)
                bars[athlete_id].update()
    except Exception:
        writer.release()
        path.unlink(missing_ok=True)
        raise
    finally:
        writer.release()
    check = cv2.VideoCapture(str(path))
    try:
        valid = round(check.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames) and check.read()[0]
    finally:
        check.release()
    if not valid:
        path.unlink(missing_ok=True)
        raise RuntimeError(f'标记视频编码不完整：{path}')


def render_pose_landing(image, row, result, event, trace, athlete_id, point, score, status):
    title = f'Demo16 {athlete_id}'
    annotated = event['point_px'] is not None and row.get('camera_segment') == event['camera_segment']
    if annotated:
        visual = dict(result, status='needs_review') if status == '待复核' else result
        canvas = annotate(image, row, visual, trace=trace, view_title=title, plan_point=point)
    else:
        canvas = image.copy()
    if row.get('person_bbox') is not None:
        x1, y1, x2, y2 = map(round, row['person_bbox'])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (94, 229, 108), 2, cv2.LINE_AA)
    if row['frame_id'] >= event['frame_id']:
        suffix = status if score is None else f'{score} 分（{status}）'
        draw_label(canvas, f'{title}  {suffix}', canvas.shape[1]//3, len(canvas)-8, (0, 200, 255), size=18)
    elif not annotated:
        draw_label(canvas, title, 4, 30, (0, 200, 255), size=18)
    return canvas
