"""Model inference and compact reusable evidence cache; no annotation access."""
from pathlib import Path
import hashlib
import inspect
import json
import os
import time
import cv2
import numpy as np
from demo13.tracking import YoloSegmenter, DescendingAthleteTrack, Instance, box_iou
from demo13.parsing import SCHPParser
from demo14.tracker import TargetTracker, Config, paper_region
from .references import timestamp
from .core import (aligned_depth, add_depth_features, _segment_depth_features, background_reference,
                   prepare_depth_features, apply_frame_depth)
from .evidence import (CameraRegistration, pack_instance, unpack_instance, complete_athlete_track, athlete_crop,
                       parse_athlete, shoe_observations, associate_feet)
from .evidence import shoe_appearance, MAX_SHOE_FRAME_GAP
from .recovery import ShoeRecovery
from .target_hit import paper_outline
from .rings import RingTracker, load_config, MODEL_VERSION
from .athlete import CandidateAssociator, AthleteConfig, candidate_sequences, choose_landing_athlete
from .core import ContactConfig

EVIDENCE_VERSION = 8
PRE_REVIEW_BATCH = {'tracking.py': 'f472a97d22f93efd9e5f7364599f7e815c1840082d22e6401393229f9da581e3',
    'parsing.py': 'ecf10790d916fa4ec3fa76ca5c885548cbce6719a629aa633071c28b5feabacb',
    'extraction.py': '516fb8150c0c09e7221f7e70762b161b11bc6a3647994341a5f628fca146451d'}
# These versions produce the same offline evidence across the frame-source and progress changes.
PRE_FRAME_SOURCE_DIGEST = 'ab618e267a49b2e96866788a4c555633946ebe87f218722328f43a4488486023'
PRE_PROGRESS_DIGEST = '0302eb00c316f4770819b5490c07dd89bdb2cfb5f544eea282798c85fce9e71b'
PRE_GEOMETRY_HELPER_DIGEST = '477d67a46064799efd65f84822731d923ccdf3379d674dafbdfbd429ccf51427'
PRE_CANDIDATE_FILTER = {
    'extraction.py': '556b8b7ac6b67288653d6f127a65cbb42e01173d7c5f93efdff8c423de47d3ed',
    'athlete.py': '2c8219879ac48a99ffc4c63f17ee7b0b68dec556c03e1989637ab3c4245ee7b0',
    'depth_features': '4ca48ff71ca4dd5c1eca997a972d4f1d36e544402ddf673b589c28e09f9f27a6',
}
PRE_LIVE_OPTIMIZATION = {
    'extraction.py': '11037f1be2d407a7cac8b29e0db7979d6ca224ccfaedcaf6fa5eb368a681d0ff',
    'athlete.py': 'bc8822b395a6ebf165b873542b12979baf1bb25054b88cc7860f29558a31c2c5',
    'evidence.py': 'b497004cacb222502fa0665db4d2edfe1ca07c4181e83d868edea6ae2b7094e6',
    'parsing.py': 'f24e5b28e61e2a861dd18cec188fb22def62db4d4b83293174da58d1d9f7e2f6',
}
EXTRACTION_CONFIG = dict(detector_sizes=[640,960], detector_conf=.15, parser="expanded_person_roi_coarse", camera="background_lk_640")
EXTRACTION_CONFIG['athlete'] = vars(AthleteConfig())
EXTRACTION_CONFIG['rings'] = dict(version=MODEL_VERSION, **vars(load_config()))
EXTRACTION_CONFIG['shoe_observations'] = dict(max_frame_gap=MAX_SHOE_FRAME_GAP,
    recovery='bounded_lower_person_rgb', appearance='shoe_hs_16x4', association='recent_scale_uncertainty')


class StaleEvidenceError(ValueError):
    """Model evidence must be recomputed, without changing historical caches."""


def feature_code_digest():
    source=''.join(inspect.getsource(f) for f in
                   (aligned_depth,add_depth_features,_segment_depth_features,background_reference,
                    prepare_depth_features,apply_frame_depth))
    return hashlib.sha256(source.encode()).hexdigest()


def role_code_digest():
    from .core import estimate
    from .rolling import rolling_support,sole_level
    source=''.join(inspect.getsource(f) for f in (estimate,rolling_support,sole_level))
    return hashlib.sha256(source.encode()).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def ground_mask(frame, found=None):
    """Conservative appearance gate: observed paper plus adjacent grassy terrain."""
    h,w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = ((hsv[:,:,0]>=18)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=30)&(hsv[:,:,2]>=40)&(hsv[:,:,2]<=230)).astype(np.uint8)
    # Perspective sky/trees are excluded by adjacency to the observed target.
    found = paper_region(frame) if found is None else found
    if found is None:
        return np.zeros((h,w), bool)
    _, ellipse, paper = found
    candidate = grass | (paper>0).astype(np.uint8)
    y0 = max(0, int(ellipse[0][1]-ellipse[1][1]*1.5))
    candidate[:y0] = 0
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(candidate)
    values,counts = np.unique(labels[paper>0], return_counts=True)
    values = values[values>0]
    if not len(values):
        return paper>0
    selected = max(values,key=lambda k: np.count_nonzero((labels==k)&(paper>0)))
    result = labels==selected
    return result


def target_coordinates(result,width,height):
    """Restore auxiliary target preview coordinates; sole inference stays native."""
    small_w,small_h=result['image_size'];sx,sy=width/small_w,height/small_h
    result['image_size']=[width,height]
    center=result['center']['point']
    if center is not None:result['center']['point']=[center[0]*sx,center[1]*sy]
    for key in ('outer_boundary','bullseye_boundary'):
        for sample in result[key]:
            if sample['point'] is not None:
                x,y=sample['point'];sample['point']=[x*sx,y*sy]
    return result


def configure_ultralytics(root):
    directory = Path(os.environ.setdefault('YOLO_CONFIG_DIR', str(root/'.cache/demo15/ultralytics')))
    (directory/'Ultralytics').mkdir(parents=True, exist_ok=True)


class DetectionModels:
    def __init__(self, root, device):
        configure_ultralytics(root)
        from ultralytics import YOLO
        self.device = device
        self.segmenter = YoloSegmenter(str(root/'yolo26n-seg.pt'), device=device)
        self.supplemental = YOLO(str(root/'yolo26n-seg.pt'))

    def detect(self, frame, n):
        instances=self.segmenter.infer(frame)
        # Independent detection covers track-ID dropouts; only geometric
        # and appearance-consistent observations can join the target later.
        extra=self.supplemental.predict(frame,imgsz=960,conf=.15,classes=[0],
                                   retina_masks=True,device=self.device,verbose=False)[0]
        return self.merge(instances, extra, n)

    def detect_batch(self, images, start):
        # Non-stream lists share one persistent tracker. Ultralytics applies
        # tracker.update in input order after the batched forward pass.
        tracked = self.segmenter.model.track(images, batch=len(images), **self.segmenter.options)
        extra = self.supplemental.predict(images, batch=len(images), imgsz=960, conf=.15,
                                         classes=[0], retina_masks=True, device=self.device, verbose=False)
        return [self.merge(self.segmenter.instances(result), other, start + offset)
                for offset, (result, other) in enumerate(zip(tracked, extra, strict=True))]

    @staticmethod
    def merge(instances, extra, n):
        if extra.masks is not None:
            masks=extra.masks.data.cpu().numpy()>.5
            for k,(box,confidence,mask) in enumerate(zip(extra.boxes.xyxy.cpu().numpy(),extra.boxes.conf.cpu().numpy(),masks)):
                if all(box_iou(np.asarray(item.bbox),box)<.5 for item in instances):
                    instances.append(Instance(-1-n*100-k,float(confidence),box.tolist(),mask,0))
        return instances


class EvidenceModels:
    def __init__(self, root, device, with_depth=True):
        configure_ultralytics(root)
        from ultralytics import YOLO
        model_path = root/'models/yolo26n-depth.pt'
        depth_model = None
        if with_depth:
            if 'depth' not in YOLO.task_map.fget(None):
                raise RuntimeError('当前 Ultralytics 不支持 depth，请使用 .venv-demo15 的 Python 解释器')
            if not model_path.exists():
                raise RuntimeError(f'缺少深度权重：{model_path}')
            depth_model = YOLO(str(model_path),task='depth')
            if depth_model.task != 'depth' or 'depth' not in depth_model.task_map:
                raise RuntimeError('当前 Ultralytics 不支持 depth，请使用 .venv-demo15')
        self.depth = depth_model
        self.device = device
        self.parser = SCHPParser(root/'third_party/Self-Correction-Human-Parsing',
                                 root/'models/exp-schp-201908261155-lip.pth', device=device)


def video_frames(cap, fps, limit):
    previous = -1.
    for i in range(limit):
        ok, frame = cap.read()
        if not ok:
            break
        t, source = timestamp(cap.get(cv2.CAP_PROP_POS_MSEC)/1000, previous, fps, i)
        previous = t
        yield frame, t, source


def predict_depth(model, frame, device, shape):
    result = model.predict(frame, imgsz=768, device=device, verbose=False)[0]
    if getattr(result, 'depth', None) is None:
        raise RuntimeError('模型未返回深度图；拒绝无深度回退')
    return aligned_depth(result.depth.data.cpu().numpy(), shape)


def prepare_scene(frame, detections, target_size):
    # Pure per-frame operations. No tracker state crosses worker threads.
    excluded = np.zeros(frame.shape[:2], np.uint8)
    for item in detections:
        excluded[unpack_instance(item).mask] = 1
    paper = paper_region(frame)
    terrain = ground_mask(frame, paper)
    outline = paper_outline(paper, excluded > 0)
    return excluded, cv2.resize(frame, target_size), paper, terrain, outline


def scene_masks(frame, terrain, excluded, cache_size):
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 80, 180)
    grass_edges = ((cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0)
                   & (cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1] > 40) & terrain)
    fit = cv2.dilate(excluded, np.ones((17, 17), np.uint8)) > 0
    fit |= grass_edges
    return (cv2.resize(fit.astype(np.uint8), cache_size, interpolation=cv2.INTER_NEAREST) > 0,
            cv2.resize(terrain.astype(np.uint8), cache_size, interpolation=cv2.INTER_NEAREST) > 0)


class SceneTracker:
    """One ordered consumer per clip owns all temporal state."""
    def __init__(self, image_size):
        self.width, self.height = image_size
        factor = min(1., 640 / max(image_size))
        self.target_size = tuple(round(n * factor) for n in image_size)
        self.camera = CameraRegistration()
        self.target = TargetTracker(Config(ring_count=2))
        self.ring = RingTracker()

    def update(self, i, frame, t, prepared):
        excluded, preview, paper, terrain, outline = prepared
        camera_info = self.camera.update(frame, excluded > 0)
        target_result = target_coordinates(self.target.update(preview, i, t), self.width, self.height)
        start = time.perf_counter()
        target_result['ring_model'] = self.ring.update(
            frame, target_result, dict(frame_id=i, timestamp=t, **camera_info), excluded > 0, found=paper)
        return camera_info, target_result, terrain, outline, time.perf_counter() - start


def observe_frames(frames, detections, streams, image_size, models, times,
                   selection_reasons, progress=None, *, candidate_frame_done=None, frame_done=None,
                   inference_for=None, scene_at=None, save_scene=None, coarse_crop_labels=None, depth_at=None, prepared_at=None):
    """Build Demo15's RGB, depth, and target evidence from a finite frame source."""
    width, height = image_size
    if scene_at is None and prepared_at is None:
        tracker = SceneTracker(image_size)
    observations=[]; depths=[]; exclusions=[]; grounds=[]
    trajectories={key:[] for key in streams}
    recoveries={key:ShoeRecovery() for key in streams}
    factor=320/max(width,height)
    cache_size=(max(32,round(width*factor)),max(32,round(height*factor)))
    depth_model, parser, device = models.depth, models.parser, models.device
    for i, (frame, t, source) in enumerate(frames):
        inference = inference_for(i, frame) if inference_for is not None and frame is not None else None
        if scene_at is not None:
            observation, terrain, depth = scene_at(i)
            observation = {**observation, 'feet': []}
            camera_info = observation
        else:
            tic = time.perf_counter()
            if prepared_at is None:
                prepared = prepare_scene(frame, detections[i], tracker.target_size)
                tracked = tracker.update(i, frame, t, prepared)
            else:
                tracked, masks = prepared_at(i)
            camera_info, target_result, terrain, outline, ring_seconds = tracked
            times['ring_preview'] += ring_seconds
            times['scene']+=time.perf_counter()-tic
            tic=time.perf_counter()
            depth=None
            if depth_model is not None:
                if depth_at is not None:
                    depth = depth_at(i, frame)
                elif inference is None:
                    depth = predict_depth(depth_model, frame, device, (height, width))
                else:
                    depth = inference.depth(lambda: predict_depth(depth_model, frame, device, (height, width)))
            times['depth']+=time.perf_counter()-tic
            observation=dict(frame_id=i,timestamp=t,timestamp_source=source,image_size=[width,height],
                             track_status='lost',track_id=None,selection_reason=selection_reasons[i],
                             person_bbox=None,parts_source='unavailable',feet=[],target=target_result,
                             paper_outline=outline,**camera_info)
            observation['person_candidate_count']=len(detections[i])
            if save_scene is not None:
                save_scene(i, terrain, depth)
        people = ((key, unpack_instance(sequence[i], 1) if sequence[i] is not None else None)
                  for key, sequence in streams.items())
        coarse_parser = recovery_parser = parser
        if inference is not None:
            prefetched = {}
            if inference.batch_size > 1:
                people = list(people)
                bounds = (athlete_crop(frame, person)[1] for _, person in people if person is not None)
                prefetched = inference.prefetch(parser, (frame[y1:y2, x1:x2] for x1, y1, x2, y2 in bounds))
            coarse_parser = inference.parser(parser, 'schp_coarse', prefetched)
            recovery_parser = inference.parser(parser, 'schp_recovery')
        for key, person in people:
            tic=time.perf_counter()
            crop_labels = coarse_crop_labels.pop((i, key), None) if coarse_crop_labels is not None else None
            labels=parse_athlete(frame,person,coarse_parser,crop_labels=crop_labels) if person is not None else None
            times['parts']+=time.perf_counter()-tic
            tic=time.perf_counter()
            labels,recovery_info=recoveries[key].update(frame,labels,person,recovery_parser,i,camera_info)
            times['observation_recovery']+=time.perf_counter()-tic
            feet=shoe_observations(labels) if labels is not None else []
            for foot in feet:
                foot['appearance']=shoe_appearance(frame,labels,foot)
                if any(box_iou(np.asarray(foot['bbox'],float),np.asarray(box,float))>.3
                       for box in recovery_info['recovered_boxes']):
                    foot['observation_source']='bootstrap_rgb' if recovery_info.get('bootstrap') else 'recovered_rgb'
                x,y=foot['point'];foot['ground_region']=bool(terrain[max(0,y-2):min(height,y+3),max(0,x-2):min(width,x+3)].any())
                foot['shoe_depth']=None
                if depth is not None:
                    x1,y1,x2,y2=foot['bbox'];shoe=(labels[y1:y2,x1:x2]==2).astype(np.uint8)
                    interior=cv2.erode(shoe,np.ones((3,3),np.uint8))>0
                    if not interior.any():interior=shoe>0
                    values=depth[y1:y2,x1:x2][interior];values=values[np.isfinite(values)&(values>0)]
                    if len(values):foot['shoe_depth']=float(np.median(values))
            row={**observation,'feet':feet,'person_bbox':person.bbox if person is not None else None,
                 'track_status':'tracked' if person is not None else 'lost','track_id':1 if person is not None else None,
                 'parts_source':'inferred' if labels is not None else 'unavailable',
                 'selection_reason':f'provisional_{key}','athlete_candidate':key,'shoe_recovery':recovery_info}
            trajectories[key].append(row)
            observation['feet'].extend(feet)
            if person is not None and candidate_frame_done is not None:
                candidate_frame_done(key)
        observations.append(observation)
        if scene_at is None and depth is not None:
            depths.append(cv2.resize(depth,cache_size,interpolation=cv2.INTER_AREA))
            if prepared_at is None:
                masks = scene_masks(frame, terrain, prepared[0], cache_size)
            exclusions.append(masks[0])
            grounds.append(masks[1])
        if frame_done is not None:
            frame_done()
        if progress is not None and i % 30 == 0:
            progress(i, len(observation['feet']))
    return observations, trajectories, recoveries, depths, exclusions, grounds, cache_size


def extract(video, destination, root, device='mps', with_depth=True, max_frames=0, contact_config=None):
    contact_config=contact_config or ContactConfig()
    detector = DetectionModels(root, device)
    evidence_models = EvidenceModels(root, device, with_depth)
    from ultralytics import __version__
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    model_path = root/'models/yolo26n-depth.pt'
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'无法打开视频：{video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width,height = int(cap.get(3)),int(cap.get(4))
    expected = int(cap.get(7))
    primary = DescendingAthleteTrack(fps=fps)
    associator = CandidateAssociator(fps)
    started=time.perf_counter(); times=dict(segmentation=0.,parts=0.,depth=0.,scene=0.,ring_preview=0.)
    times['observation_recovery']=0.
    times['candidate_association']=times['candidate_selection']=0.
    # First pass: retain actual detections so a late identity lock can be
    # propagated backwards without using a reference frame or annotation.
    detections=[]; selections=[]; selection_reasons=[]
    detection_started=time.perf_counter()
    try:
        while not max_frames or len(detections)<max_frames:
            ok,frame=cap.read()
            if not ok:break
            n=len(detections)
            instances=detector.detect(frame,n)
            logical,status=primary.update(instances,n,frame)
            packed=[pack_instance(item,frame) for item in instances]
            association_started=time.perf_counter()
            associator.update(packed,n,(width,height))
            times['candidate_association']+=time.perf_counter()-association_started
            choice=next((item for item in packed if item['track_id']==primary.source_track_id),None) if status=='tracked' else None
            detections.append(packed);selections.append(choice);selection_reasons.append(primary.reason)
            if n%60==0:print(f'{Path(video).name}：目标检测 {n}/{expected}',flush=True)
    finally:
        cap.release()
    times['segmentation']=time.perf_counter()-detection_started
    selections=complete_athlete_track(detections,selections,fps)
    streams,profiles=candidate_sequences(detections,selections,(width,height))
    def progress(i, feet_count):
        print(f'{Path(video).name}：{i}/{expected} 帧，候选 {len(streams)}，脚部 {feet_count}，耗时 {time.perf_counter()-started:.1f}秒',flush=True)

    cap = cv2.VideoCapture(str(video))
    try:
        observations, trajectories, recoveries, depths, exclusions, grounds, cache_size = observe_frames(
            video_frames(cap, fps, len(detections)), detections, streams, (width, height),
            evidence_models, times, selection_reasons, progress)
    finally:
        cap.release()
    i = len(observations)
    if not max_frames and i!=expected:
        raise RuntimeError(f'视频未完整解码：{i}/{expected}，不执行正式评估')
    if not i:
        raise ValueError('视频为空')
    times['contact_refinement']=0.
    ref=reliable=None
    if with_depth:
        depths=np.asarray(depths,np.float32)
        ref,reliable=add_depth_features(observations,depths,np.asarray(exclusions),np.asarray(grounds))
        np.savez_compressed(destination/'depth_cache.npz',depth=depths,exclusions=np.asarray(exclusions),grounds=np.asarray(grounds),ground_reference=ref,reliable=reliable)
    selection_started=time.perf_counter()
    chosen,role_diagnostics,role_reason=choose_landing_athlete(trajectories,contact_config)
    times['candidate_selection']+=time.perf_counter()-selection_started
    if chosen is not None:
        selected_rows=trajectories[chosen]
        for row,scene in zip(selected_rows,observations):
            row['selection_reason']='confirmed_'+chosen
            row['person_candidate_count']=scene['person_candidate_count']
            row['athlete_selection_status']=role_reason
            if 'depth_scale' in scene:row['depth_scale']=scene['depth_scale']
        observations=selected_rows;selections=streams[chosen]
    else:
        for row in observations:
            row.update(feet=[],athlete_selection_status=role_reason,selection_reason=role_reason)
        selections=[None]*len(observations)
    associate_feet(observations)
    packed_size=(width*height+7)//8
    masks=np.zeros((len(observations),packed_size),np.uint8);valid=np.zeros(len(observations),bool)
    for n,item in enumerate(selections):
        if item is not None:masks[n]=item['mask'];valid[n]=True
    np.savez_compressed(destination/'athlete_masks.npz',masks=masks,valid=valid,image_shape=np.array([height,width]))
    candidate_report=dict(selected=chosen,status=role_reason,profiles=profiles,roles=role_diagnostics,
        frames=[dict(frame_id=n,legacy_reason=selection_reasons[n],detections=[
            {key:item[key] for key in ('track_id','candidate_id','candidate_association','bbox','confidence')} for item in items])
            for n,items in enumerate(detections)])
    save_json(destination/'athlete_candidates.json',candidate_report)
    metadata=dict(athlete_code_sha256=digest(Path(__file__).with_name('athlete.py')),
                  role_code_sha256=role_code_digest(),
                  candidates_sha256=digest(destination/'athlete_candidates.json'),
                  selection_contact_config=contact_config.to_dict(),athlete_selection=role_reason,
                  athlete_masks_sha256=digest(destination/'athlete_masks.npz'),
                  recovery_code_sha256=digest(Path(__file__).with_name('recovery.py')),
                  observation_recovery=dict(calls=sum(r.calls for r in recoveries.values()),
                      parser_inferences=sum(r.calls for r in recoveries.values()),
                      bootstrap_calls=sum(r.bootstrap_calls for r in recoveries.values()),
                      recovered_shoes=sum(r.recovered for r in recoveries.values())),
                  ring_code_sha256=digest(Path(__file__).with_name('rings.py')),
                  target_outline_code_sha256=hashlib.sha256(inspect.getsource(paper_outline).encode()).hexdigest(),evidence_version=EVIDENCE_VERSION, extraction_config=EXTRACTION_CONFIG, video=str(Path(video).resolve()),video_sha256=digest(video),fps=fps,
                  image_size=[width,height],frames=i,expected_frames=expected,complete=i==expected,
                  with_depth=with_depth,device=device,ultralytics=__version__,elapsed_seconds=time.perf_counter()-started,
                  stage_seconds=times,depth_cache_size=list(cache_size),code_sha256=digest(__file__), evidence_code_sha256=digest(Path(__file__).with_name('evidence.py')),
                  feature_code_sha256=feature_code_digest(),
                  dependency_sha256={name:digest(root/'scripts/demo13'/name) for name in ('tracking.py','parsing.py','contact.py')},
                  target_tracking='paper_and_bullseye_640_preview_native_event_refinement',models={p.name:digest(p) for p in [root/'yolo26n-seg.pt',root/'models/exp-schp-201908261155-lip.pth']+([model_path] if with_depth else [])})
    save_json(destination/'metadata.json',metadata)
    with (destination/'frames.jsonl').open('w',encoding='utf-8') as stream:
        for o in observations:stream.write(json.dumps(o,ensure_ascii=False,allow_nan=False)+'\n')
    return observations,metadata


def load_cache(path,video=None,contact_config=None):
    path=Path(path)
    metadata=json.loads((path/'metadata.json').read_text())
    if metadata.get('evidence_version') != EVIDENCE_VERSION or metadata.get('extraction_config') != EXTRACTION_CONFIG:
        raise StaleEvidenceError('证据缓存版本或提取配置已过期，请重新提取')
    if metadata.get('athlete_code_sha256') not in (digest(Path(__file__).with_name('athlete.py')), PRE_GEOMETRY_HELPER_DIGEST, PRE_LIVE_OPTIMIZATION['athlete.py'], PRE_CANDIDATE_FILTER['athlete.py']):
        raise StaleEvidenceError('运动员候选关联代码已变化，请重新提取')
    if metadata.get('role_code_sha256') != role_code_digest():
        raise StaleEvidenceError('运动员角色证据判定代码已变化，请重新提取')
    if contact_config is not None and metadata.get('selection_contact_config') != contact_config.to_dict():
        raise StaleEvidenceError('运动员角色确认配置已变化，请重新提取')
    candidate_path=path/'athlete_candidates.json'
    if not candidate_path.exists() or digest(candidate_path)!=metadata.get('candidates_sha256'):
        raise StaleEvidenceError('运动员候选诊断缺失或校验失败，请重新提取')
    if metadata.get('ring_code_sha256') != digest(Path(__file__).with_name('rings.py')):
        raise StaleEvidenceError('靶环模型代码已变化，请重新提取')
    if metadata.get('recovery_code_sha256') != digest(Path(__file__).with_name('recovery.py')):
        raise StaleEvidenceError('鞋部补检代码已变化，请重新提取')
    if (metadata.get('code_sha256') not in (digest(__file__), 'e0799b8e28f962cbcb6a2df32234cc5ddcb157548611fc31cd3f57306d66dd95', PRE_REVIEW_BATCH['extraction.py'], PRE_FRAME_SOURCE_DIGEST, PRE_PROGRESS_DIGEST, PRE_LIVE_OPTIMIZATION['extraction.py'], PRE_CANDIDATE_FILTER['extraction.py'])
            or metadata.get('evidence_code_sha256') not in (digest(Path(__file__).with_name('evidence.py')), PRE_LIVE_OPTIMIZATION['evidence.py'])):
        raise StaleEvidenceError('证据提取代码已变化，请重新提取')
    if metadata.get('target_outline_code_sha256') != hashlib.sha256(inspect.getsource(paper_outline).encode()).hexdigest():
        raise StaleEvidenceError('外轮廓提取代码已变化，请重新提取')
    mask_path=path/'athlete_masks.npz'
    if not mask_path.exists() or digest(mask_path)!=metadata.get('athlete_masks_sha256'):
        raise StaleEvidenceError('按需精修掩膜缺失或校验失败，请重新提取')
    if metadata.get('feature_code_sha256') not in (feature_code_digest(), PRE_CANDIDATE_FILTER['depth_features']):
        raise StaleEvidenceError('深度特征提取代码已变化，请重新提取')
    root=Path(__file__).resolve().parents[2]
    for name,expected in metadata.get('dependency_sha256',{}).items():
        if expected not in (digest(root/'scripts/demo13'/name), PRE_REVIEW_BATCH.get(name, '')) and (name != 'parsing.py' or expected != PRE_LIVE_OPTIMIZATION[name]):
            raise StaleEvidenceError('共享提取代码已变化，请重新提取')
    for name,expected in metadata['models'].items():
        weight=root/name if name=='yolo26n-seg.pt' else root/'models'/name
        if not weight.exists() or digest(weight)!=expected:
            raise StaleEvidenceError('模型权重已变化，请重新提取')
    if video is not None and metadata['video_sha256']!=digest(video):
        raise ValueError('缓存与输入视频校验值不一致')
    rows=[json.loads(v) for v in (path/'frames.jsonl').read_text().splitlines()]
    if any(row['frame_id']!=i or (i and row['timestamp']<=rows[i-1]['timestamp']) for i,row in enumerate(rows)):
        raise ValueError('缓存帧号或时间戳不连续')
    if len(rows)!=metadata['frames']:
        raise ValueError('缓存帧数不一致')
    return rows,metadata
